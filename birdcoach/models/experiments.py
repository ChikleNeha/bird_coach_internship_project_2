"""Ablation grid -> reports/experiments.csv (resumable).  ``python -m birdcoach.models.experiments [names...]``"""
from __future__ import annotations

import sys

import pandas as pd

from birdcoach.config import get_settings
from birdcoach.models.trainer import TrainConfig, train

GRID = {
    "gru_h40_ref": {}, "no_behaviour": {"use_behaviour": False}, "lstm_h40": {"rnn": "lstm"}, "gru_h16": {"hidden": 16},
    "gru_h96": {"hidden": 96}, "lam_0_no_halflife_loss": {"lam": 0.0}, "lam_1.0": {"lam": 1.0}, "consistency_0.3": {"cons_weight": 0.3},
}


def main(names: list[str]) -> None:
    s = get_settings()
    out = s.root / "reports" / "experiments.csv"
    rows = pd.read_csv(out).to_dict("records") if out.exists() else []
    done = {r["name"] for r in rows}
    for name in names or GRID:
        if name in done:
            continue
        cfg = TrainConfig(epochs=20, patience=4, max_len=s.max_len, **GRID[name])
        r = train(cfg, s.processed_dir, None, verbose=False)
        o = r["metrics"]["test"]["overall"]
        rows.append({"name": name, **{k: GRID[name][k] for k in GRID[name]}, "val_auc": r["metrics"]["best_val_auc"], "test_auc": o["auc"], "brier": o["brier"],
                     "ece": o["ece"], "mae_p": o["mae_p"], "mae_log2h": o["mae_log2h"], "params": r["metrics"]["n_params"], "secs": r["metrics"]["train_secs"]})
        pd.DataFrame(rows).to_csv(out, index=False)
        print(rows[-1], flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
