import argparse, json, yaml
from pathlib import Path
import numpy as np
import pandas as pd

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default="outputs/run_log.jsonl")
    ap.add_argument("--config", default="configs/exp.yaml")
    ap.add_argument("--method", default="kl", choices=["kl","ed"])
    ap.add_argument("--out", default="outputs/kl_calibration.txt")
    ap.add_argument("--k_sigma", type=float, default=3.0, help="Set threshold = mean + k_sigma*std (pre-drift)")
    ap.add_argument("--percentile", type=float, default=None, help="Alternatively use this pre-drift percentile (e.g., 99.5)")
    args = ap.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    rows = [json.loads(x) for x in Path(args.log).read_text(encoding="utf-8").splitlines()]
    df = pd.DataFrame(rows)
    if "round" not in df.columns:
        raise SystemExit("Log missing 'round' column")
    warmup_B = int((cfg.get("trigger",{}) or {}).get("warmup_B", 30))
    drift_events = (cfg.get("cohorts", {}) or {}).get("drift", [])
    drift_onset = int(min(ev["round"] for ev in drift_events)) if drift_events else int(cfg.get("drift_round",100))

    # Pre-drift, after warmup, only rounds where stage2 ran
    if "stage2_ran" in df.columns:
        mask = (df["round"] > warmup_B) & (df["round"] < drift_onset) & (df["stage2_ran"]==True)
    else:
        mask = (df["round"] > warmup_B) & (df["round"] < drift_onset)
    pre = df.loc[mask, "stage2_stat"].dropna().values
    if pre.size == 0:
        print("No pre-drift Stage-2 stats; falling back to all pre-drift rounds (may be empty).")
        pre = df.loc[(df["round"] > warmup_B) & (df["round"] < drift_onset), "stage2_stat"].dropna().values
    if pre.size == 0:
        raise SystemExit("No pre-drift stage2_stat to calibrate from.")

    mu = float(np.mean(pre))
    sd = float(np.std(pre, ddof=1)) if pre.size > 1 else 0.0
    pctl = float(np.percentile(pre, args.percentile)) if args.percentile is not None else None
    thr = pctl if pctl is not None else float(mu + args.k_sigma*sd)

    out_lines = [
        f"Method={args.method}",
        f"Warmup_B={warmup_B}, Drift_onset={drift_onset}",
        f"Pre-drift samples={pre.size}",
        f"Mean_pre={mu:.6f}, Std_pre={sd:.6f}",
        f"Suggested_threshold={'p'+str(args.percentile) if pctl is not None else f'mean+{args.k_sigma}*std'} = {thr:.6f}",
    ]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text("\n".join(out_lines), encoding="utf-8")
    print("\n".join(out_lines))

if __name__ == "__main__":
    main()
