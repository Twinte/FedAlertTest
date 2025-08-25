import argparse, json, yaml
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages


def infer_warmup_B(df: pd.DataFrame, fallback: int) -> int:
    """
    Prefer config B; if the log has a non-null theta, use first non-null theta round
    (theta appears only after warm-up).
    """
    if "theta" in df.columns and df["theta"].notna().any():
        idx = df["theta"].first_valid_index()
        if idx is not None and "round" in df.columns:
            return int(df.loc[idx, "round"])
    return int(fallback)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", type=str, default="outputs/run_log.jsonl")
    ap.add_argument("--config", type=str, default="configs/exp.yaml")
    ap.add_argument("--outdir", type=str, default="outputs/plots_fl")
    ap.add_argument("--report", type=str, default="outputs/fl_report.pdf")
    args = ap.parse_args()

    log_path = Path(args.log)
    cfg_path = Path(args.config)
    assert log_path.exists(), f"Missing log at {log_path}"
    assert cfg_path.exists(), f"Missing config at {cfg_path}"

    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    # Drift onset = first cohort drift event (global view)
    drift_events = (cfg.get("cohorts", {}) or {}).get("drift", [])
    drift_onset = int(min(ev["round"] for ev in drift_events)) if drift_events else int(cfg.get("drift_round", 100))

    warmup_B_cfg = int((cfg.get("trigger", {}) or {}).get("warmup_B", 30))
    stage2_method = str(cfg.get("stage2_method", "ed")).lower()
    if stage2_method == "kl":
        stage2_thresh = cfg.get("stage2_kl_thresh", None)
        stage2_label = "KL statistic"
    else:
        stage2_thresh = cfg.get("stage2_ed_thresh", None)
        stage2_label = "ED statistic"

    # Load log
    rows = [json.loads(x) for x in log_path.read_text(encoding="utf-8").splitlines()]
    df = pd.DataFrame(rows)
    if "round" not in df.columns:
        raise RuntimeError("run_log.jsonl appears malformed (no 'round' column).")

    df["round"] = df["round"].astype(int)
    for col in ["trigger", "confirmed", "stage2_ran"]:
        if col not in df.columns:
            df[col] = False
    df["trigger"] = df["trigger"].astype(bool)
    df["confirmed"] = df["confirmed"].astype(bool)
    df["stage2_ran"] = df["stage2_ran"].astype(bool)

    B = infer_warmup_B(df, fallback=warmup_B_cfg)

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    pdf = PdfPages(args.report)

    # --- Figure 1: rhat and theta timeline with markers ---
    plt.figure()
    if "rhat" in df.columns:
        plt.plot(df["round"], df["rhat"], label="rhat")
    if "theta" in df.columns and df["theta"].notna().any():
        plt.plot(df["round"], df["theta"].fillna(method="ffill"), label="theta")
    plt.axvline(B, linestyle="--", label=f"warm-up B={B}")
    plt.axvline(drift_onset, linestyle="--", label=f"drift onset={drift_onset}")
    # Mark triggers/confirmations
    for t in df.loc[df["trigger"], "round"].tolist():
        plt.axvline(int(t), alpha=0.12)
    for c in df.loc[df["confirmed"], "round"].tolist():
        plt.axvline(int(c), alpha=0.4)
    plt.title("Alert rate and threshold over time")
    plt.xlabel("Round"); plt.ylabel("Value"); plt.legend(); plt.tight_layout()
    p1 = outdir / "timeline_rhat_theta.png"; plt.savefig(p1); pdf.savefig(); plt.close()

    # --- Figure 2: Stage-2 statistic when it runs ---
    if "stage2_stat" in df.columns:
        plt.figure()
        x = df.loc[df["stage2_ran"], "round"]
        y = df.loc[df["stage2_ran"], "stage2_stat"]
        if not x.empty:
            plt.plot(x, y)
        if stage2_thresh is not None:
            try:
                plt.axhline(float(stage2_thresh), linestyle="--")
            except Exception:
                pass
        plt.title("Stage-2 statistic (only when verifier ran)")
        plt.xlabel("Round"); plt.ylabel(stage2_label); plt.tight_layout()
        p2 = outdir / "stage2_stat.png"; plt.savefig(p2); pdf.savefig(); plt.close()

    pdf.close()
    print(f"Saved plots to {outdir} and report to {args.report}")


if __name__ == "__main__":
    main()
