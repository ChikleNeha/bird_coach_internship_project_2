"""Import the real Duolingo HLR dataset (``learning_traces.13m.csv``) into BirdCoach's raw tables.

Columns: p_recall, timestamp (unix s), delta (s since this lexeme was last practised), user_id, learning_language,
ui_language, lexeme_id, lexeme_string, history_seen, history_correct, session_seen, session_correct.

IMPORTANT shape difference: one HLR row = ONE (learner, word) *practice session* (session_seen exercises of which
session_correct were right), not one exercise. We therefore EXPAND each row into ``session_seen`` exercise events
(``session_correct`` of them correct, in random order — the order inside a session is not in the data, so any
within-session sequence signal is artificial). There is no response time, exercise format or client in the file.
The original p_recall / delta are kept on the first expanded event as the half-life supervision labels.

    python -m birdcoach.data.hlr_import data/learning_traces.13m.csv --language en --max-users 3000
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from birdcoach.config import get_settings
from birdcoach.data.seeds import LEVELS, all_seeds

USECOLS = ["p_recall", "timestamp", "delta", "user_id", "learning_language", "ui_language", "lexeme_id", "lexeme_string",
           "history_seen", "history_correct", "session_seen", "session_correct"]
LEMMA = r"^[^/]+/(?P<lemma>[^<]+)"


def zipf_level(z: float) -> str:
    return "A1" if z >= 5.5 else "A2" if z >= 4.8 else "B1" if z >= 4.0 else "B2"


def _filter_chunks(csv: Path, language: str, chunksize: int):
    for ch in pd.read_csv(csv, usecols=USECOLS, chunksize=chunksize,
                          dtype={"user_id": "string", "learning_language": "category", "ui_language": "category", "lexeme_id": "string",
                                 "lexeme_string": "string", "session_seen": "int32", "session_correct": "int32", "history_seen": "int32",
                                 "history_correct": "int32", "delta": "float64", "p_recall": "float32", "timestamp": "int64"}):
        yield ch[ch["learning_language"] == language]


def select_scope(csv: Path, language: str, top_lexemes: int, max_users: int, min_rows: int, seed: int, chunksize: int) -> tuple[set[str], set[str]]:
    """Pass 1: most frequent lexemes, then learners with enough rows on them (random sample of max_users)."""
    lex_counts: pd.Series = pd.Series(dtype="int64")
    for ch in _filter_chunks(csv, language, chunksize):
        lex_counts = lex_counts.add(ch["lexeme_id"].value_counts(), fill_value=0)
    keep_lex = set(lex_counts.nlargest(top_lexemes).index.astype(str))
    user_counts: pd.Series = pd.Series(dtype="int64")
    for ch in _filter_chunks(csv, language, chunksize):
        user_counts = user_counts.add(ch.loc[ch["lexeme_id"].isin(keep_lex), "user_id"].value_counts(), fill_value=0)
    eligible = user_counts[user_counts >= min_rows].index.astype(str).to_numpy()
    rng = np.random.default_rng(seed)
    users = set(rng.choice(eligible, min(max_users, len(eligible)), replace=False)) if len(eligible) else set()
    return keep_lex, users


def expand_sessions(rows: pd.DataFrame, seed: int, max_per_row: int = 20) -> pd.DataFrame:
    """One HLR row -> ``session_seen`` exercise events with exactly ``session_correct`` correct ones (random order)."""
    rng = np.random.default_rng(seed)
    n = rows["session_seen"].clip(1, max_per_row).to_numpy()
    k = np.minimum(rows["session_correct"].to_numpy(), n)
    row_idx = np.repeat(np.arange(len(rows)), n)
    pos = np.arange(len(row_idx)) - np.repeat(np.cumsum(n) - n, n)
    rank = pd.Series(rng.random(len(row_idx))).groupby(row_idx).rank(method="first").to_numpy() - 1
    correct = (rank < k[row_idx]).astype("int8")
    first = pos == 0
    base = rows.iloc[row_idx].reset_index(drop=True)
    has_hist = (base["history_seen"].to_numpy() > 0) & first
    ev = pd.DataFrame({
        "user_id": base["user_id"].astype(str).to_numpy(),
        "ts": pd.to_datetime(base["timestamp"].to_numpy() + pos * 20, unit="s", utc=True),  # 20 s between exercises
        "lexeme_id": base["lexeme_id"].astype(str).to_numpy(),
        "exercise_format": "reverse_translate", "session_type": "lesson", "client": "web",  # not in the dataset
        "correct": correct,
        "response_time_s": np.float32(np.nan),  # not in the dataset -> hesitation features become 0
        "hlr_p_recall": np.where(has_hist, base["p_recall"].to_numpy(), np.nan).astype("float32"),
        "hlr_delta_h": np.where(has_hist, base["delta"].to_numpy() / 3600.0, np.nan).astype("float32"),
    })
    ev["ts"] = ev["ts"].astype("datetime64[us, UTC]")
    return ev


def build_lexeme_raw(rows: pd.DataFrame) -> pd.DataFrame:
    """Lexeme table with CEFR level = Zipf band (wordfreq), overridden by the hand-assigned seed levels."""
    from wordfreq import zipf_frequency

    lex = rows[["lexeme_id", "lexeme_string"]].drop_duplicates("lexeme_id").reset_index(drop=True)
    lemma = lex["lexeme_string"].astype(str).str.extract(LEMMA)["lemma"].fillna("")
    seed_level = {s.lemma: s.level for s in all_seeds()}
    lex["seed_level"] = [seed_level.get(lm) or zipf_level(zipf_frequency(lm, "en")) for lm in lemma]
    lex["lexeme_id"] = lex["lexeme_id"].astype(str)
    return lex


def import_hlr(csv: Path, out_dir: Path, language: str = "en", top_lexemes: int = 2000, max_users: int = 3000, min_rows: int = 30,
               seed: int = 7, chunksize: int = 1_000_000) -> dict[str, int]:
    keep_lex, users = select_scope(csv, language, top_lexemes, max_users, min_rows, seed, chunksize)
    if not users:
        raise SystemExit(f"no learners with learning_language == {language!r} and >= {min_rows} rows; lower --min-rows")
    parts = []
    for ch in _filter_chunks(csv, language, chunksize):
        parts.append(ch[ch["user_id"].isin(users) & ch["lexeme_id"].isin(keep_lex)])
    rows = pd.concat(parts, ignore_index=True).sort_values(["user_id", "timestamp"], kind="stable").reset_index(drop=True)
    ev = expand_sessions(rows, seed)
    first = rows.groupby("user_id")["timestamp"].min()
    ui = rows.groupby("user_id")["ui_language"].agg(lambda s: s.value_counts().index[0])
    learners = pd.DataFrame({"user_id": first.index.astype(str), "countries": "XX",
                             "first_seen_ts": pd.to_datetime(first.to_numpy(), unit="s", utc=True), "l1": ui.reindex(first.index).astype(str).to_numpy(), "l2": language})
    out_dir.mkdir(parents=True, exist_ok=True)
    ev.to_parquet(out_dir / "events_raw.parquet", index=False)
    learners.to_parquet(out_dir / "learners_raw.parquet", index=False)
    build_lexeme_raw(rows).to_parquet(out_dir / "lexeme_raw.parquet", index=False)
    return {"hlr_rows": len(rows), "events": len(ev), "learners": len(learners), "lexemes": len(keep_lex)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", type=Path)
    ap.add_argument("--language", default="en", help="learning_language to keep (en = people learning English)")
    ap.add_argument("--top-lexemes", type=int, default=2000)
    ap.add_argument("--max-users", type=int, default=3000)
    ap.add_argument("--min-rows", type=int, default=30)
    a = ap.parse_args()
    stats = import_hlr(a.csv, get_settings().raw_dir, a.language, a.top_lexemes, a.max_users, a.min_rows)
    print(stats, "-> now run: python -m birdcoach.data.build")


if __name__ == "__main__":
    main()
