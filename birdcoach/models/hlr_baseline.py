"""Half-Life Regression baseline (Settles & Meeder 2016) + logistic-regression baseline.

HLR:  h_hat = 2^(theta . x),  x = [sqrt(hist_correct+1), sqrt(hist_wrong+1), lexeme one-hot, bias]
Loss = (p - p_hat)^2 + alpha (log2 h - log2 h_hat)^2 + lambda ||theta||^2
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from sklearn.linear_model import LogisticRegression


class HalfLifeRegression:
    def __init__(self, n_lex: int, alpha: float = 0.01, l2: float = 1e-4, epochs: int = 300, lr: float = 0.05) -> None:
        self.n_lex, self.alpha, self.l2, self.epochs, self.lr = n_lex, alpha, l2, epochs, lr
        self.theta = torch.zeros(2 + n_lex + 1)
        self.first_p = 0.5

    def _x(self, hc: np.ndarray, hw: np.ndarray, lex: np.ndarray) -> torch.Tensor:
        n = len(hc)
        x = torch.zeros(n, 2 + self.n_lex + 1)
        x[:, 0] = torch.from_numpy(np.sqrt(hc + 1.0)).float()
        x[:, 1] = torch.from_numpy(np.sqrt(hw + 1.0)).float()
        x[torch.arange(n), 2 + torch.from_numpy(lex - 1).long()] = 1.0
        x[:, -1] = 1.0
        return x

    def fit(self, df: pd.DataFrame) -> HalfLifeRegression:
        """df: rows with HLR observations: hist_correct, hist_wrong, lex, dt_h (>0), p_obs, y_log2_h."""
        x = self._x(df["hc"].to_numpy(), df["hw"].to_numpy(), df["lex"].to_numpy())
        dt = torch.from_numpy(df["dt_h"].to_numpy()).float()
        p = torch.from_numpy(df["p_obs"].to_numpy()).float()
        yh = torch.from_numpy(df["y_log2_h"].to_numpy()).float()
        theta = torch.zeros_like(self.theta, requires_grad=True)
        opt = torch.optim.Adam([theta], lr=self.lr)
        for _ in range(self.epochs):
            opt.zero_grad()
            z = (x @ theta).clamp(-2, 12.7)
            p_hat = torch.exp2(-dt / torch.exp2(z))
            loss = ((p - p_hat) ** 2).mean() + self.alpha * ((yh - z) ** 2).mean() + self.l2 * (theta**2).sum()
            loss.backward()
            opt.step()
        self.theta = theta.detach()
        return self

    @torch.inference_mode()
    def predict_p(self, hc: np.ndarray, hw: np.ndarray, lex: np.ndarray, dt_h: np.ndarray) -> np.ndarray:
        z = (self._x(hc, hw, lex) @ self.theta).clamp(-2, 12.7).numpy()
        p = np.exp2(-np.clip(dt_h, 0, None) / np.exp2(z))
        return np.where(dt_h > 0, p, self.first_p)

    @torch.inference_mode()
    def predict_z(self, hc: np.ndarray, hw: np.ndarray, lex: np.ndarray) -> np.ndarray:
        return (self._x(hc, hw, lex) @ self.theta).clamp(-2, 12.7).numpy()


def logreg_features(df: pd.DataFrame, n_lex: int) -> sp.csr_matrix:
    n = len(df)
    dt = df["dt_h"].to_numpy()
    first = (dt <= 0).astype(float)
    dense = np.stack([np.log1p(np.where(dt > 0, dt, 24 * 365.0)) / 5.0, first, np.sqrt(df["hc"] + 1.0) / 5.0,
                      np.sqrt(df["hw"] + 1.0) / 5.0], 1)
    lex = sp.csr_matrix((np.ones(n), (np.arange(n), df["lex"].to_numpy() - 1)), shape=(n, n_lex))
    fmt = sp.csr_matrix((np.ones(n), (np.arange(n), df["fmt"].to_numpy() - 1)), shape=(n, 3))
    return sp.hstack([sp.csr_matrix(dense), lex, fmt]).tocsr()


def fit_logreg(df: pd.DataFrame, n_lex: int) -> LogisticRegression:
    return LogisticRegression(C=1.0, max_iter=500).fit(logreg_features(df, n_lex), df["y"].to_numpy())
