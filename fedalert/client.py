from __future__ import annotations
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from typing import Dict, Tuple, Any

class TinyMLP(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 2),
        )
    def forward(self, x):
        return self.net(x)

def get_loss_fn():
    return nn.CrossEntropyLoss(reduction="mean")

class FedAlertClient:
    """
    Minimal client that trains locally and computes A_k = |L_before - L_after|,
    then emits a 1-bit alert via local threshold tau_k = mu + z * sigma learned in warm-up.
    """
    def __init__(self, cid: str, x: np.ndarray, y: np.ndarray, cfg: Dict[str, Any]):
        self.cid = cid
        self.x = torch.from_numpy(x)
        self.y = torch.from_numpy(y)
        self.cfg = cfg
        self.model = TinyMLP(self.x.shape[1], hidden=cfg.get("hidden", 32))
        self.loss_fn = get_loss_fn()
        self.device = torch.device("cpu")
        self.model.to(self.device)

        # Local thresholding state
        self.B = int(cfg["trigger"]["warmup_B"])
        self.z = float(cfg.get("client_z", 2.0))
        self.ak_hist = []  # store A_k during warm-up
        self.mu = None
        self.sigma = None
        self.round = 0

    def get_weights(self):
        return {k: v.detach().cpu().numpy() for k, v in self.model.state_dict().items()}

    def set_weights(self, weights: Dict[str, np.ndarray]):
        state = {k: torch.from_numpy(v) for k, v in weights.items()}
        self.model.load_state_dict(state, strict=True)

    def _local_epoch(self, lr=0.05, epochs=1, batch=64):
        self.model.train()
        opt = optim.SGD(self.model.parameters(), lr=lr, momentum=0.0)
        n = self.x.size(0)
        idx = torch.randperm(n)
        xb = self.x[idx]
        yb = self.y[idx]
        loss_val = None
        for _ in range(epochs):
            for i in range(0, n, batch):
                x_i = xb[i:i+batch].to(self.device)
                y_i = yb[i:i+batch].to(self.device)
                logits = self.model(x_i.float())
                loss = self.loss_fn(logits, y_i.long())
                opt.zero_grad()
                loss.backward()
                opt.step()
                loss_val = loss.detach().item()
        return float(loss_val if loss_val is not None else 0.0)

    def _evaluate_loss(self):
        self.model.eval()
        with torch.no_grad():
            logits = self.model(self.x.float().to(self.device))
            loss = self.loss_fn(logits, self.y.long().to(self.device)).item()
        return float(loss)

    def fit_one_round(self, global_weights: Dict[str, np.ndarray]) -> Tuple[Dict[str, np.ndarray], Dict[str, float]]:
        self.round += 1
        self.set_weights(global_weights)

        # Loss before
        L_before = self._evaluate_loss()
        # Train
        L_after = None
        L_last = None
        for _ in range(int(self.cfg.get("local_epochs", 1))):
            L_last = self._local_epoch(lr=self.cfg.get("lr", 0.05), epochs=1, batch=self.cfg.get("batch", 64))
        L_after = self._evaluate_loss()

        A_k = abs(L_before - L_after)

        # Warm-up collect
        if self.round <= self.B:
            self.ak_hist.append(A_k)
            a_bit = 0
        else:
            if self.mu is None:
                arr = np.array(self.ak_hist) if len(self.ak_hist) > 0 else np.array([A_k])
                self.mu = float(arr.mean())
                self.sigma = float(arr.std() + 1e-6)
            tau = self.mu + self.z * self.sigma
            a_bit = int(A_k > tau)

        # Optional randomized response for LDP
        q = float(self.cfg.get("ldp_q", 0.0))
        if q > 0.0:
            flip = (np.random.rand() < q)
            if flip:
                a_bit = 1 - a_bit

        weights = self.get_weights()
        metrics = {"A_k": float(A_k), "a_bit": int(a_bit), "round": int(self.round),
                   "L_before": float(L_before), "L_after": float(L_after)}
        return weights, metrics
