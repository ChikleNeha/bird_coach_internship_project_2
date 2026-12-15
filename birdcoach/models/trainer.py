"""Trainer: AdamW + warm-up/cosine LR, grad clipping, masked composite loss, early stopping on val AUC,
checkpointing, temperature scaling, registry write.  ``python -m birdcoach.models.trainer``."""
from __future__ import annotations

import argparse
import copy
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from birdcoach.config import get_settings
from birdcoach.models.calibration import TemperatureScaler, ece
from birdcoach.models.dataset import BucketBatchSampler, LearnerSequenceDataset, collate_padded, load_split
from birdcoach.models.losses import composite_loss
from birdcoach.models.network import MiniBirdbrain
from birdcoach.models.predict import all_metrics, predict_frame
from birdcoach.models.registry import ModelRegistry

LEVELS = ["A1", "A2", "B1", "B2"]


@dataclass
class TrainConfig:
    hidden: int = 40
    rnn: str = "gru"
    lam: float = 0.3
    huber_delta: float = 1.0
    cons_weight: float = 0.0
    use_behaviour: bool = True
    epochs: int = 40
    batch_size: int = 32
    lr: float = 8e-3
    weight_decay: float = 1e-2
    warmup_steps: int = 60
    patience: int = 6
    grad_clip: float = 1.0
    max_len: int = 200
    seed: int = 7


class EarlyStopping:
    def __init__(self, patience: int) -> None:
        self.patience, self.best, self.bad = patience, -math.inf, 0

    def step(self, score: float) -> tuple[bool, bool]:
        """returns (improved, should_stop)"""
        if score > self.best + 1e-5:
            self.best, self.bad = score, 0
            return True, False
        self.bad += 1
        return False, self.bad >= self.patience


class Checkpointer:
    def __init__(self) -> None:
        self.state: dict[str, torch.Tensor] | None = None

    def save(self, model: torch.nn.Module) -> None:
        self.state = copy.deepcopy(model.state_dict())

    def restore(self, model: torch.nn.Module) -> None:
        if self.state is not None:
            model.load_state_dict(self.state)


def _lr_lambda(warmup: int, total: int) -> Any:
    def f(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        prog = (step - warmup) / max(1, total - warmup)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, prog))) * 0.95 + 0.05

    return f


def set_seed(seed: int) -> None:
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train(cfg: TrainConfig, processed_dir: Path, models_dir: Path | None, verbose: bool = True) -> dict[str, Any]:
    set_seed(cfg.seed)
    torch.set_num_threads(max(1, torch.get_num_threads()))
    meta = json.loads((processed_dir / "meta.json").read_text())
    splits = {s: LearnerSequenceDataset(load_split(processed_dir, s), cfg.max_len) for s in ("train", "val", "test")}
    model = MiniBirdbrain(meta["n_lex"], meta["n_skill"], cfg.hidden, cfg.rnn, use_behaviour=cfg.use_behaviour)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    tr = splits["train"]
    sampler = BucketBatchSampler(tr.lengths(), cfg.batch_size, shuffle=True, seed=cfg.seed)
    dl = DataLoader(tr, batch_sampler=sampler, collate_fn=collate_padded)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda(cfg.warmup_steps, cfg.epochs * len(dl)))
    es, ckpt, curve = EarlyStopping(cfg.patience), Checkpointer(), []
    t0 = time.time()
    for epoch in range(cfg.epochs):
        model.train()
        tot, n = 0.0, 0
        for b in dl:
            out = model(b)
            loss, _ = composite_loss(out, b, cfg.lam, cfg.huber_delta, cfg.cons_weight)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()
            sched.step()
            tot, n = tot + float(loss.detach()), n + 1
        vdf = predict_frame(model, splits["val"])
        val_auc = float(roc_auc_score(vdf["y"], vdf["logit"]))
        curve.append({"epoch": epoch + 1, "train_loss": tot / n, "val_auc": val_auc, "secs": round(time.time() - t0, 1)})
        if verbose:
            print(curve[-1], flush=True)
        improved, stop = es.step(val_auc)
        if improved:
            ckpt.save(model)
        if stop:
            break
    ckpt.restore(model)

    vdf, tdf = predict_frame(model, splits["val"]), predict_frame(model, splits["test"])
    scaler = TemperatureScaler()
    T = scaler.fit(vdf["logit"].to_numpy(), vdf["y"].to_numpy())
    model.temperature.fill_(T)
    p_test_raw = 1 / (1 + np.exp(-tdf["logit"].to_numpy()))
    p_test = scaler.transform(tdf["logit"].to_numpy())
    metrics = {
        "test": all_metrics(tdf, p_test), "test_uncalibrated": all_metrics(tdf, p_test_raw)["overall"],
        "val": all_metrics(vdf, scaler.transform(vdf["logit"].to_numpy()))["overall"],
        "best_val_auc": es.best, "curve": curve, "train_secs": round(time.time() - t0, 1),
        "n_params": sum(p.numel() for p in model.parameters()),
    }
    calibration = {"temperature": T, "ece_before": ece(p_test_raw, tdf["y"].to_numpy()), "ece_after": ece(p_test, tdf["y"].to_numpy())}
    config = {**asdict(cfg), "n_lex": meta["n_lex"], "n_skill": meta["n_skill"]}
    result: dict[str, Any] = {"config": config, "metrics": metrics, "calibration": calibration}
    if models_dir is not None:
        # cold-start centroids: mean final state per learner level on train windows
        model.eval()
        sums = {lv: np.zeros(cfg.hidden) for lv in LEVELS}
        cnt = {lv: 0 for lv in LEVELS}
        with torch.inference_mode():
            for b in DataLoader(tr, batch_sampler=BucketBatchSampler(tr.lengths(), 64, shuffle=False), collate_fn=collate_padded):
                h = model.encode(b)
                last = h[torch.arange(h.shape[0]), b["lengths"] - 1].numpy()
                for hv, c in zip(last, b["cefr"].tolist(), strict=True):
                    sums[LEVELS[c]] += hv
                    cnt[LEVELS[c]] += 1
        centroids = {lv: (sums[lv] / max(1, cnt[lv])).tolist() for lv in LEVELS}
        reg = ModelRegistry(models_dir)
        version = reg.save(model, config, metrics, calibration, extras={"centroids": centroids})
        reg.promote(version)
        result["version"] = version
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=TrainConfig.epochs)
    ap.add_argument("--hidden", type=int, default=40)
    ap.add_argument("--rnn", default="gru")
    a = ap.parse_args()
    s = get_settings()
    res = train(TrainConfig(epochs=a.epochs, hidden=a.hidden, rnn=a.rnn, max_len=s.max_len), s.processed_dir, s.models_dir)
    o = res["metrics"]["test"]["overall"]
    print(json.dumps({"version": res["version"], "test_overall": o, "T": res["calibration"]["temperature"]}, indent=2))


if __name__ == "__main__":
    main()
