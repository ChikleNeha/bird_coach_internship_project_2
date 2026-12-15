"""Run a model over a dataset and compute metrics (overall + slices)."""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from birdcoach.models.calibration import brier, ece
from birdcoach.models.dataset import BucketBatchSampler, LearnerSequenceDataset, collate_padded


@torch.inference_mode()
def predict_frame(model: torch.nn.Module, ds: LearnerSequenceDataset, batch_size: int = 128) -> pd.DataFrame:
    model.eval()
    dl = DataLoader(ds, batch_sampler=BucketBatchSampler(ds.lengths(), batch_size, shuffle=False), collate_fn=collate_padded)
    rows: list[pd.DataFrame] = []
    for b in dl:
        out = model(b)
        m = b["mask"].bool()
        uid = np.repeat(b["user_id"][:, None], m.shape[1], 1)
        rows.append(pd.DataFrame({
            "user_id": uid[m.numpy()], "event_idx": b["nevent_idx"][m].numpy(), "y": b["y"][m].numpy(),
            "logit": out["logits"][m].numpy(), "z": out["z"][m].numpy(), "dt_h": b["ndt_h"][m].numpy(),
            "mask_h": b["mask_h"][m].numpy(), "y_log2_h": b["y_log2_h"][m].numpy(), "p_obs": b["p_obs"][m].numpy(),
            "fmt": b["nfmt"][m].numpy(), "cold": b["ncold"][m].numpy(), "cefr": b["cefr"].unsqueeze(1).expand_as(m)[m].numpy(),
        }))
    return pd.concat(rows, ignore_index=True)


def recall_metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    if len(y) == 0 or len(np.unique(y)) < 2:
        return {"auc": float("nan"), "brier": float("nan"), "ece": float("nan"), "n": int(len(y))}
    return {"auc": float(roc_auc_score(y, p)), "brier": brier(p, y), "ece": ece(p, y), "n": int(len(y))}


def halflife_metrics(df: pd.DataFrame) -> dict[str, float]:
    h = df[df["mask_h"] > 0]
    if h.empty:
        return {"mae_p": float("nan"), "mae_log2h": float("nan"), "n_h": 0}
    p_hat = np.exp2(-h["dt_h"].to_numpy() / np.exp2(h["z"].to_numpy()))
    return {"mae_p": float(np.mean(np.abs(h["p_obs"].to_numpy() - p_hat))),
            "mae_log2h": float(np.mean(np.abs(h["y_log2_h"].to_numpy() - h["z"].to_numpy()))), "n_h": int(len(h))}


def all_metrics(df: pd.DataFrame, p: np.ndarray) -> dict[str, Any]:
    out: dict[str, Any] = {"overall": {**recall_metrics(df["y"].to_numpy(), p), **halflife_metrics(df)}}
    slices: dict[str, Callable[[pd.DataFrame], pd.Series]] = {
        "cold_start": lambda d: d["cold"] > 0, "long_gap_gt7d": lambda d: d["dt_h"] > 168,
        "fmt_reverse_translate": lambda d: d["fmt"] == 1, "fmt_reverse_tap": lambda d: d["fmt"] == 2,
        "fmt_listen": lambda d: d["fmt"] == 3, "cefr_A1": lambda d: d["cefr"] == 0, "cefr_A2": lambda d: d["cefr"] == 1,
        "cefr_B1": lambda d: d["cefr"] == 2, "cefr_B2": lambda d: d["cefr"] == 3,
    }
    for name, fn in slices.items():
        sel = fn(df).to_numpy()
        out[name] = {**recall_metrics(df["y"].to_numpy()[sel], p[sel]), **halflife_metrics(df[sel])}
    return out
