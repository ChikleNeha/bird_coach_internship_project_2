"""Temperature scaling, Brier score and ECE."""
from __future__ import annotations

import numpy as np
import torch


def brier(p: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean((p - y) ** 2))


def ece(p: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    total = 0.0
    for m in range(bins):
        sel = idx == m
        if sel.any():
            total += sel.mean() * abs(y[sel].mean() - p[sel].mean())
    return float(total)


def reliability_bins(p: np.ndarray, y: np.ndarray, bins: int = 10) -> list[tuple[float, float, int]]:
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    return [(float(p[idx == m].mean()), float(y[idx == m].mean()), int((idx == m).sum())) for m in range(bins) if (idx == m).any()]


class TemperatureScaler:
    """Fit a single T > 0 on validation logits by minimising NLL; p = sigmoid(s / T)."""

    def __init__(self) -> None:
        self.T = 1.0

    def fit(self, logits: np.ndarray, y: np.ndarray) -> float:
        s = torch.tensor(logits, dtype=torch.float64)
        t = torch.tensor(y, dtype=torch.float64)
        log_T = torch.zeros((), dtype=torch.float64, requires_grad=True)
        opt = torch.optim.LBFGS([log_T], lr=0.5, max_iter=100)

        def closure() -> torch.Tensor:
            opt.zero_grad()
            loss = torch.nn.functional.binary_cross_entropy_with_logits(s / log_T.exp(), t)
            loss.backward()
            return loss

        opt.step(closure)
        self.T = float(log_T.exp().item())
        return self.T

    def transform(self, logits: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-logits / self.T))
