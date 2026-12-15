"""The importer is tested on a generated file with the real HLR column layout (the real 1.3 GB file is not available here)."""
import numpy as np
import pandas as pd
import pytest

from birdcoach.data.build import build
from birdcoach.data.hlr_import import expand_sessions, import_hlr
from birdcoach.data.seeds import content_seeds

COLS = ["p_recall", "timestamp", "delta", "user_id", "learning_language", "ui_language", "lexeme_id", "lexeme_string",
        "history_seen", "history_correct", "session_seen", "session_correct"]


def fake_hlr(path, n_en=120, n_other=30, seed=0):
    rng = np.random.default_rng(seed)
    lex = [(f"{s.lexeme_string.split('/')[0][:6]}{i:04x}", s.lexeme_string) for i, s in enumerate(content_seeds()[:60])]
    lex += [(f"fill{i:04x}", f"zebra{i}/zebra{i}<n><sg>") for i in range(10)]
    rows = []
    for u in range(n_en + n_other):
        lang, ui = ("en", rng.choice(["es", "pt", "it"])) if u < n_en else ("de", "en")
        t = 1.36e9 + rng.integers(0, 1e6)
        last, seen, corr = {}, {}, {}
        for _ in range(50):
            t += rng.integers(60, 86_400)
            j = rng.integers(0, len(lex))
            ss = int(rng.integers(1, 5)); sc = int(rng.binomial(ss, 0.75))
            rows.append((sc / ss, int(t), int(t - last[j]) if j in last else 0, f"u:{lang}{u}", lang, ui, lex[j][0], lex[j][1],
                         seen.get(j, 0), corr.get(j, 0), ss, sc))
            last[j], seen[j], corr[j] = t, seen.get(j, 0) + ss, corr.get(j, 0) + sc
    pd.DataFrame(rows, columns=COLS).to_csv(path, index=False)


def test_expand_sessions_preserves_counts_and_labels():
    rows = pd.DataFrame({"p_recall": [0.5, 1.0], "timestamp": [1_360_000_000, 1_360_100_000], "delta": [7200.0, 0.0], "user_id": ["u", "u"],
                         "lexeme_id": ["a", "b"], "history_seen": [3, 0], "history_correct": [2, 0], "session_seen": [4, 2], "session_correct": [2, 2]})
    ev = expand_sessions(rows, seed=1)
    assert len(ev) == 6 and ev.groupby("lexeme_id")["correct"].sum().to_dict() == {"a": 2, "b": 2}
    first_a = ev[(ev.lexeme_id == "a")].iloc[0]
    assert first_a.hlr_p_recall == 0.5 and abs(first_a.hlr_delta_h - 2.0) < 1e-6  # seconds -> hours
    assert ev[ev.lexeme_id == "b"]["hlr_p_recall"].isna().all()  # first exposure: no half-life label


def test_import_build_and_train_smoke(tmp_path):
    csv = tmp_path / "learning_traces.13m.csv"
    fake_hlr(csv)
    raw, proc = tmp_path / "raw", tmp_path / "processed"
    stats = import_hlr(csv, raw, language="en", top_lexemes=100, max_users=100, min_rows=30, chunksize=2000)
    assert stats["learners"] == 100 and stats["events"] >= stats["hlr_rows"]
    ev = pd.read_parquet(raw / "events_raw.parquet")
    assert ev["user_id"].str.startswith("u:en").all()  # German learners filtered out
    meta = build(raw, proc)
    assert meta["n_events"] > 5000
    from birdcoach.models.trainer import TrainConfig, train

    r = train(TrainConfig(epochs=1, max_len=100), proc, None, verbose=False)
    assert 0.3 < r["metrics"]["best_val_auc"] < 1.0
