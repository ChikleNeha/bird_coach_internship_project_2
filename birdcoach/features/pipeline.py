"""Vectorised clickstream feature pipeline (no iterrows / itertuples / apply(axis=1))."""
from __future__ import annotations

import numpy as np
import pandas as pd

SESSION_GAP = pd.Timedelta(minutes=30)
HL_MIN_H, HL_MAX_H = 0.25, 274 * 24.0  # 15 minutes .. 274 days


def clean_events(ev: pd.DataFrame) -> pd.DataFrame:
    """Drop duplicates, null/negative response times, clip at the 99.5th percentile per format, sort."""
    ev = ev.drop_duplicates(subset=["user_id", "lexeme_id", "ts", "correct"]).copy()
    rt = ev["response_time_s"].astype("float32")
    ev["response_time_s"] = rt.where(rt > 0)
    cap = ev.groupby("exercise_format", observed=True)["response_time_s"].transform(lambda s: s.quantile(0.995))
    ev["response_time_s"] = ev["response_time_s"].clip(upper=cap).astype("float32")
    return ev.sort_values(["user_id", "ts"], kind="stable").reset_index(drop=True)


def add_sessions(ev: pd.DataFrame) -> pd.DataFrame:
    """New session when the gap to the previous event of the same user exceeds 30 minutes."""
    gap = ev.groupby("user_id", observed=True)["ts"].diff()
    new = gap.isna() | (gap > SESSION_GAP)
    sess_no = new.groupby(ev["user_id"], observed=True).cumsum()
    ev["session_id"] = ev["user_id"].astype(str) + "_s" + sess_no.astype(str)
    ev["event_idx"] = ev.groupby("user_id", observed=True).cumcount().astype("int32")
    ev["event_id"] = ev["user_id"].astype(str) + "_" + ev["event_idx"].astype(str)
    ev["pos_in_session"] = ev.groupby("session_id", observed=True).cumcount().astype("int16")
    return ev


def add_lags(ev: pd.DataFrame) -> pd.DataFrame:
    """delta_t_h = hours since this learner last saw this lexeme (null on first exposure) + exposure counters."""
    g = ev.groupby(["user_id", "lexeme_id"], observed=True)
    ev["delta_t_h"] = (g["ts"].diff().dt.total_seconds() / 3600).astype("float32")
    seen = g.cumcount()
    hc = g["correct"].cumsum() - ev["correct"]
    ev["history_seen"] = seen.astype("int32")
    ev["history_correct"] = hc.astype("int32")
    ev["history_wrong"] = (seen - hc).astype("int32")
    return ev


def add_hesitation(ev: pd.DataFrame, window: int = 50, min_periods: int = 10) -> pd.DataFrame:
    """Rolling z-score of log(response_time) per user x format, shifted by one to avoid leakage."""
    ev["log_rt"] = np.log(ev["response_time_s"]).astype("float32")
    g = ev.groupby(["user_id", "exercise_format"], observed=True)["log_rt"]
    mean = g.transform(lambda s: s.rolling(window, min_periods=min_periods).mean().shift(1))
    std = g.transform(lambda s: s.rolling(window, min_periods=min_periods).std().shift(1))
    z = (ev["log_rt"] - mean) / std.clip(lower=0.05)
    ev["hesitation_z"] = z.fillna(0.0).clip(-5, 5).astype("float32")
    ev["hint_peek"] = ((ev["hesitation_z"] > 2.0) & (ev["correct"] == 1)).astype("int8")
    return ev


def add_error_streak(ev: pd.DataFrame) -> pd.DataFrame:
    """Consecutive wrong answers *before* this event inside the session (reset trick from the PRD)."""
    keys = [ev["user_id"], ev["session_id"]]
    reset = ev["correct"].groupby(keys, observed=True).cumsum()
    wrong = (1 - ev["correct"]).astype("int16")
    incl = wrong.groupby([ev["user_id"], ev["session_id"], reset], observed=True).cumsum()
    ev["error_streak"] = incl.groupby(keys, observed=True).shift(1).fillna(0).astype("int16")
    return ev


def add_abandonment(ev: pd.DataFrame) -> pd.DataFrame:
    """Session abandoned iff short (<60% of the learner's median for that session_type) AND ended badly AND
    the next session starts > 24h later."""
    g = ev.groupby("session_id", observed=True)
    ses = g.agg(
        user_id=("user_id", "first"), session_type=("session_type", "first"), start=("ts", "min"), end=("ts", "max"),
        n=("correct", "size"), last_hz=("hesitation_z", "last"),
    )
    last2_err = ev.groupby("session_id", observed=True)["correct"].apply(lambda s: int((s.tail(2) == 0).any()))
    ses["last2_err"] = last2_err.reindex(ses.index).to_numpy()
    ses = ses.sort_values(["user_id", "start"])
    med = ses.groupby(["user_id", "session_type"], observed=True)["n"].transform("median")
    next_start = ses.groupby("user_id", observed=True)["start"].shift(-1)
    gap_next = (next_start - ses["end"]).dt.total_seconds() / 3600
    ses["abandoned"] = (
        (ses["n"] < 0.6 * med) & ((ses["last2_err"] == 1) | (ses["last_hz"] > 1.5)) & (gap_next > 24)
    ).astype("int8")
    ev["abandoned_session"] = ev["session_id"].map(ses["abandoned"]).fillna(0).astype("int8")
    return ev


def add_cyclic(ev: pd.DataFrame) -> pd.DataFrame:
    hour = ev["ts"].dt.hour + ev["ts"].dt.minute / 60
    dow = ev["ts"].dt.dayofweek
    ev["hour_sin"] = np.sin(2 * np.pi * hour / 24).astype("float32")
    ev["hour_cos"] = np.cos(2 * np.pi * hour / 24).astype("float32")
    ev["dow_sin"] = np.sin(2 * np.pi * dow / 7).astype("float32")
    ev["dow_cos"] = np.cos(2 * np.pi * dow / 7).astype("float32")
    return ev


def half_life_labels(p_recall: pd.Series, delta_h: pd.Series) -> pd.DataFrame:
    """h = -dt / log2(p) with p clipped to [1e-4, 1-1e-4] and h clipped to [15 min, 274 d]; returns log2 h + mask.

    First exposures (null dt) and rows without an HLR observation get mask 0.
    """
    p = p_recall.astype("float64").clip(1e-4, 1 - 1e-4)
    h = (-delta_h.astype("float64") / np.log2(p)).clip(HL_MIN_H, HL_MAX_H)
    ok = p_recall.notna() & delta_h.notna() & (delta_h > 0)
    return pd.DataFrame(
        {"y_log2_h": np.log2(h).where(ok).astype("float32"), "mask_h": ok.astype("int8")}, index=p_recall.index
    )


def build_event_features(ev: pd.DataFrame) -> pd.DataFrame:
    ev = clean_events(ev)
    ev = add_sessions(ev)
    ev = add_lags(ev)
    ev = add_hesitation(ev)
    ev = add_error_streak(ev)
    ev = add_abandonment(ev)
    ev = add_cyclic(ev)
    lab = half_life_labels(ev["hlr_p_recall"], ev["hlr_delta_h"])
    return pd.concat([ev, lab], axis=1)
