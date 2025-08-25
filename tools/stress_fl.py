import argparse, json, yaml, tempfile, subprocess, time
from pathlib import Path
import pandas as pd

def run_once(base_cfg, edits):
    cfg = json.loads(json.dumps(base_cfg))  # deep copy
    # apply dotted-key edits
    for k, v in edits.items():
        parts = k.split(".")
        obj = cfg
        for p in parts[:-1]:
            if p not in obj or obj[p] is None:
                obj[p] = {}
            obj = obj[p]
        obj[parts[-1]] = v

    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as tf:
        yaml.safe_dump(cfg, tf, sort_keys=False)
        tmp_cfg = tf.name

    t0 = time.time()
    subprocess.run(["python", "run_sim.py", "--config", tmp_cfg], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    dur = time.time() - t0

    # Read global log and compute metrics
    rows = [json.loads(x) for x in Path("outputs/run_log.jsonl").read_text(encoding="utf-8").splitlines()]
    df = pd.DataFrame(rows)

    warmup_B = int(cfg.get("trigger",{}).get("warmup_B",30))
    drift_events = (cfg.get("cohorts",{}) or {}).get("drift", [])
    drift_onset = int(min(ev["round"] for ev in drift_events)) if drift_events else int(cfg.get("drift_round",100))

    pre = (df["round"] > warmup_B) & (df["round"] < drift_onset)
    post = (df["round"] >= drift_onset)

    FAR_pre = float(df.loc[pre, "trigger"].mean()) if pre.any() else 0.0
    det_rounds = df.loc[post & df["trigger"], "round"]
    conf_rounds = df.loc[post & df["confirmed"], "round"]
    det_delay = int(det_rounds.iloc[0] - drift_onset) if len(det_rounds) > 0 else None
    conf_delay = int(conf_rounds.iloc[0] - drift_onset) if len(conf_rounds) > 0 else None

    return {"FAR_pre": FAR_pre, "det_delay": det_delay, "conf_delay": conf_delay, "run_time_sec": round(dur, 3)}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_config", default="configs/exp.yaml")
    ap.add_argument("--out_csv", default="outputs/stress_results.csv")
    args = ap.parse_args()

    with open(args.base_config, "r", encoding="utf-8") as f:
        base_cfg = yaml.safe_load(f)

    # --- UPDATED PARAMETER SWEEPS FOR TARGETED STRESS TEST ---
    feature_shifts = [0.3, 0.4, 0.5]  # Focus on the lower boundary of detection
    fit_fracs = [0.5, 0.6]           # Use the high-performing participation rates
    sketches = [24]                  # Keep sketch size fixed
    ldps = [0.0]                     # Disable LDP for a clean signal
    # ---------------------------------------------------------

    rows = []
    for fs in feature_shifts:
        for ff in fit_fracs:
            for sk in sketches:
                for q in ldps:
                    edits = {
                        "fit_fraction": float(ff),
                        "stage2_sketch": int(sk),
                        "ldp_q": float(q),
                        "stage2_method": "kl",
                        "cohorts.drift": [
                            {"round": 100, "cohorts": [0], "feature_shift": float(fs), "label_flip_p": 0.0},
                            {"round": 150, "cohorts": [2], "feature_shift": float(fs+0.1), "label_flip_p": 0.0},
                        ],
                    }
                    m = run_once(base_cfg, edits)
                    m.update({"feature_shift": fs, "fit_fraction": ff, "stage2_sketch": sk, "ldp_q": q})
                    rows.append(m)

    out = pd.DataFrame(rows)
    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out_csv, index=False)
    print(f"Wrote {args.out_csv} with {len(out)} rows")

if __name__ == "__main__":
    main()