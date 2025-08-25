import argparse, yaml, numpy as np
from typing import Dict, Any
from fedalert.datasets import make_synthetic_partitions, apply_cohort_drift
from fedalert.client import FedAlertClient
from fedalert.strategy import FedAlertStrategy

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, default="configs/exp.yaml")
    ap.add_argument("--baseline", action="store_true", help="Run in baseline (always-on Stage-2) mode.")
    args = ap.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    num_clients = int(cfg.get("num_clients", 30))
    feats = int(cfg.get("n_features", 20))
    parts = make_synthetic_partitions(
        num_clients, n_features=feats, samples_per_client=cfg.get("samples_per_client", 400)
    )

    # ---- Cohorts ----
    cohorts = {}
    props = (cfg.get("cohorts", {}) or {}).get("proportions", None)
    C = int((cfg.get("cohorts", {}) or {}).get("count", 1))
    if props is None:
        props = [1.0 / C] * C
    sizes = np.random.multinomial(num_clients, props)
    ids = np.arange(num_clients)
    np.random.shuffle(ids)
    start = 0
    for c, n in enumerate(sizes):
        cohorts[c] = [str(x) for x in ids[start:start+n]]
        start += n

    # Drift schedule
    drift_events = (cfg.get("cohorts", {}) or {}).get("drift", [])
    drift_schedule = {int(ev["round"]): ev for ev in drift_events}
    drift_active = {c: False for c in cohorts.keys()}

    # Reverse map: client -> cohort
    client_to_cohort = {}
    for c, idlist in cohorts.items():
        for cid in idlist:
            client_to_cohort[str(cid)] = int(c)

    # ---- Clients ----
    clients: Dict[str, FedAlertClient] = {}
    for cid in range(num_clients):
        cl = FedAlertClient(str(cid), parts[str(cid)]["x"], parts[str(cid)]["y"], cfg)
        clients[str(cid)] = cl

    # Init global weights
    init_w = clients["0"].get_weights()
    strat = FedAlertStrategy(cfg, init_w, cohorts=cohorts, baseline_mode=args.baseline)

    rounds = int(cfg.get("rounds", 200))
    fit_frac = float(cfg.get("fit_fraction", 0.2))
    m_participants = max(1, int(round(num_clients * fit_frac)))

    for r in range(1, rounds + 1):
        # Apply drift events
        if r in drift_schedule:
            apply_cohort_drift(parts, cohorts, r, drift_schedule, drift_active)

        # Sample participants
        selected = np.random.choice(list(clients.keys()), size=m_participants, replace=False).tolist()
        w_curr = strat.weights

        # Local fit
        results = []
        for cid in selected:
            nw, met = clients[cid].fit_one_round(w_curr)
            met["cohort"] = int(client_to_cohort[cid])  # pass cohort id with metrics
            results.append((cid, nw, met))

        # Aggregate + server hook
        strat.aggregate_fit(results)
        strat.on_round_end(results)

    print("Done. Check the 'outputs' directory for logs.")

if __name__ == "__main__":
    main()