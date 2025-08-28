# FedAlert — Proper FL Experiment (Simulation)

This repo runs a **real training loop** with persistent clients and a simple MLP (PyTorch),
while keeping coordination light-weight (single-process simulation). It implements the full FedAlert chain:
- Clients compute **A_k = |L_before - L_after|** and send **1-bit alerts** (with optional randomized response).
- Server applies **Stage-1 trigger** (Hoeffding or CUSUM).
- Server runs **Stage-2 (data-free)**: energy distance on **update sketches** (random projections of model deltas).
- **Cohort localization** via staggered drift schedule (applied to client partitions).

## Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python run_sim.py --config configs/exp.yaml
```

Outputs:
- `outputs/run_log.jsonl` — per-round r̂, θ, trigger, and **confirmed** flags.
- You can reuse the earlier analysis scripts to compute FAR, delays, and draw plots.

## Key knobs (in `configs/exp.yaml`)
- Stage-1: `trigger.kind`, `warmup_B`, `alpha_FAR` (or CUSUM `h`, `p1_guess`)
- Client alerting: `client_z` (local τ_k), `ldp_q` (randomized response)
- Stage-2: `update_dim`, `stage2_sketch`, `baseline_max`, `stage2_ed_thresh`
- Drift: under `cohorts.drift`, choose which cohorts drift and when, with `feature_shift` and (optional) `label_flip_p`

## Notes
- This uses a **single-process** simulation (not Flower’s multi-process engine) to keep it simple and reproducible. The API mirrors a FL loop (broadcast → local fit → aggregate).
- Swap to a real FL framework later by plugging the client `fit_one_round` and the strategy into Flower/FedML hooks.
- Client é o cliente, o servidor é composto pela strategy.py, trigger.py (Estágio 1) e verify_df.py (Estágio 2).
