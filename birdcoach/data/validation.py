"""Lightweight schema + sanity checks (raise ValueError with all failures listed)."""
from __future__ import annotations

import pandas as pd


def validate_events(ev: pd.DataFrame) -> None:
    errs: list[str] = []
    if ev["event_id"].duplicated().any():
        errs.append("event_id not unique")
    if not set(ev["correct"].unique()) <= {0, 1}:
        errs.append("correct not in {0,1}")
    if (ev["delta_t_h"].dropna() < 0).any():
        errs.append("negative delta_t_h")
    if (ev["response_time_s"].dropna() <= 0).any():
        errs.append("non-positive response_time_s survived cleaning")
    mono = ev.groupby("user_id", observed=True)["ts"].apply(lambda s: s.is_monotonic_increasing)
    if not mono.all():
        errs.append("ts not monotonic within user")
    if ev.duplicated(["user_id", "lexeme_id", "ts", "correct"]).any():
        errs.append("duplicate events survived")
    if ev["error_streak"].min() < 0:
        errs.append("negative error_streak")
    if errs:
        raise ValueError("; ".join(errs))


def validate_catalog(cat: pd.DataFrame) -> None:
    errs: list[str] = []
    if cat["lexeme_id"].duplicated().any():
        errs.append("lexeme_id not unique")
    if cat[["surface", "lemma", "pos", "grammar_skill_id", "cefr_level"]].isna().any().any():
        errs.append("nulls in catalog key columns")
    if errs:
        raise ValueError("; ".join(errs))
