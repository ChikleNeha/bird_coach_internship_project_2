"""Synthetic stand-in for the HLR traces + SLAM es_en logs.

The sandbox this repo was built in cannot reach the Duolingo dataset hosts, so ``make data`` generates
clickstream data with a *known* forgetting process (p = 2^(-dt/h), h grows after a correct answer and shrinks
after an error) and the same raw columns the real loaders expose. Swap in real data by writing the same raw
parquet files (see ``loaders.py``). Randomness is seeded with ``numpy.random.default_rng(7)``.
Vectorised across learners; the only Python loop is over time steps.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from birdcoach.data.seeds import LEVELS, all_seeds

FORMATS = np.array(["reverse_translate", "reverse_tap", "listen"])
SESSION_TYPES = np.array(["lesson", "practice", "test"])
CLIENTS = np.array(["ios", "android", "web"])
COUNTRIES = np.array(["US", "CA", "GB", "AU", "IN"])


@dataclass(frozen=True)
class SynthConfig:
    n_learners: int = 600
    min_events: int = 180
    max_events: int = 360
    seed: int = 7


def lexeme_raw() -> pd.DataFrame:
    seeds = [s for s in all_seeds() if s.topic != "function_words" or s.pos == "pr"]
    ids = [hashlib.md5(s.lexeme_string.encode()).hexdigest()[:8] for s in seeds]
    return pd.DataFrame(
        {"lexeme_id": ids, "lexeme_string": [s.lexeme_string for s in seeds], "seed_level": [s.level for s in seeds]}
    )


def generate(cfg: SynthConfig = SynthConfig()) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(cfg.seed)
    lex = lexeme_raw()
    n_lex = len(lex)
    lvl_idx = lex["seed_level"].map({lv: i for i, lv in enumerate(LEVELS)}).to_numpy()
    diff = 0.55 * lvl_idx + rng.normal(0, 0.45, n_lex)  # lexeme difficulty

    n = cfg.n_learners
    n_ev = rng.integers(cfg.min_events, cfg.max_events + 1, n)
    T = int(n_ev.max())
    theta = rng.normal(0, 0.8, n)  # learner ability
    start_level = rng.choice(4, n, p=[0.55, 0.25, 0.15, 0.05])
    pace = rng.uniform(55, 110, n)  # events per level step

    log2h = 6.0 + 1.0 * theta[:, None] - 0.7 * diff[None, :] + rng.normal(0, 0.35, (n, n_lex))
    last_t = np.full((n, n_lex), np.nan)  # hours since epoch of learner clock
    seen = np.zeros((n, n_lex), dtype=np.int32)
    clock = np.zeros(n)  # hours
    streak = np.zeros(n, dtype=np.int32)

    cols: dict[str, list[np.ndarray]] = {k: [] for k in
        ["t_h", "lex", "fmt", "stype", "client", "correct", "rt", "hlr_p", "hlr_dh", "step", "p_true"]}
    fmt_pref = rng.dirichlet([3, 2, 1.5], n)
    client_of = rng.choice(3, n, p=[0.45, 0.4, 0.15])
    rows = np.arange(n)

    for t in range(T):
        active = t < n_ev
        level_now = np.minimum(3, start_level + (t // pace).astype(int))
        # pick a lexeme: 55% review a seen one, else a fresh one at/below current level
        allowed = lvl_idx[None, :] <= level_now[:, None]
        w = allowed * (0.2 + 2.5 * (seen > 0) * (rng.random((n, 1)) < 0.7)) + 1e-9
        w = w * np.where(lvl_idx[None, :] == level_now[:, None], 1.6, 1.0)
        cdf = np.cumsum(w / w.sum(1, keepdims=True), 1)
        lexi = (rng.random((n, 1)) > cdf).sum(1).clip(0, n_lex - 1)

        # time advances: intra-session ~25 s; session end -> long gap
        end_sess = (rng.random(n) < 0.04) | ((streak >= 3) & (rng.random(n) < 0.4))
        gap_h = np.where(end_sess, np.exp(rng.normal(np.log(26), 0.9, n)), rng.exponential(25 / 3600, n))
        clock = clock + gap_h
        dt = clock - last_t[rows, lexi]
        first = np.isnan(dt)
        p_mem = np.where(first, 1 / (1 + np.exp(-(theta - diff[lexi] + 1.8))),
                         2.0 ** (-np.nan_to_num(dt, nan=0.0) / 2.0 ** log2h[rows, lexi]))
        p_true = 0.04 + 0.92 * p_mem
        correct = (rng.random(n) < p_true).astype(np.int8)

        rt = np.exp(rng.normal(np.log(4.0) + 0.9 * (1 - p_true), 0.35, n))
        rt = np.where(rng.random(n) < 0.004, rt * 40, rt)  # phone left open
        n_try = rng.integers(1, 6, n)
        hlr_p = rng.binomial(n_try, p_true) / n_try
        has_hlr = (rng.random(n) < 0.45) & ~first

        # memory update
        d = np.where(correct == 1, 0.9, -0.5) + rng.normal(0, 0.1, n)
        log2h[rows, lexi] = np.clip(log2h[rows, lexi] + d, -1.5, 11.0)
        last_t[rows, lexi] = clock
        seen[rows, lexi] += 1
        streak = np.where(correct == 1, 0, streak + 1)

        cols["t_h"].append(np.where(active, clock, np.nan))
        cols["lex"].append(lexi)
        cols["fmt"].append((rng.random((n, 1)) > np.cumsum(fmt_pref, 1)).sum(1).clip(0, 2))
        cols["stype"].append(rng.choice(3, n, p=[0.6, 0.35, 0.05]))
        cols["client"].append(np.where(rng.random(n) < 0.9, client_of, rng.integers(0, 3, n)))
        cols["correct"].append(correct)
        cols["rt"].append(rt)
        cols["hlr_p"].append(np.where(has_hlr, hlr_p, np.nan))
        cols["hlr_dh"].append(np.where(has_hlr, dt, np.nan))
        cols["step"].append(np.full(n, t))
        cols["p_true"].append(p_true)

    flat = {k: np.stack(v, 1) for k, v in cols.items()}  # [n, T]
    mask = ~np.isnan(flat["t_h"])
    uids = np.array([f"u_{hashlib.md5(f'{cfg.seed}-{i}'.encode()).hexdigest()[:8]}" for i in range(n)])
    first_ts = pd.Timestamp("2026-01-05", tz="UTC") + pd.to_timedelta(rng.integers(0, 120 * 24, n), unit="h")

    base_ts = first_ts.tz_localize(None).to_numpy().astype("datetime64[ns]")
    offs_ns = (np.nan_to_num(flat["t_h"]) * 3600e9).astype("int64").astype("timedelta64[ns]")
    ev = pd.DataFrame({
        "user_id": np.broadcast_to(uids[:, None], (n, T))[mask],
        "ts": (base_ts[:, None] + offs_ns)[mask],
        "lexeme_id": lex["lexeme_id"].to_numpy()[flat["lex"][mask]],
        "exercise_format": FORMATS[flat["fmt"][mask]],
        "session_type": SESSION_TYPES[flat["stype"][mask]],
        "client": CLIENTS[flat["client"][mask]],
        "correct": flat["correct"][mask],
        "response_time_s": flat["rt"][mask].astype("float32"),
        "hlr_p_recall": flat["hlr_p"][mask].astype("float32"),
        "hlr_delta_h": flat["hlr_dh"][mask].astype("float32"),
        "p_true": flat["p_true"][mask].astype("float32"),  # simulator ground truth: dev/oracle checks only
    })
    ev["ts"] = pd.to_datetime(ev["ts"], utc=True)

    # real-world dirt the pipeline must handle: bad response times + duplicate events
    bad = rng.random(len(ev)) < 0.01
    ev.loc[bad, "response_time_s"] = rng.choice([-1.0, np.nan], bad.sum())
    dup = ev.sample(frac=0.005, random_state=cfg.seed)
    ev = pd.concat([ev, dup], ignore_index=True)

    learners = pd.DataFrame({"user_id": uids, "countries": rng.choice(COUNTRIES, n), "first_seen_ts": first_ts,
                             "l1": "en", "l2": "es"})
    return {"events_raw": ev, "learners_raw": learners, "lexeme_raw": lex}


def write_raw(out_dir: Path, cfg: SynthConfig = SynthConfig()) -> dict[str, pd.DataFrame]:
    out_dir.mkdir(parents=True, exist_ok=True)
    tables = generate(cfg)
    for name, df in tables.items():
        df.to_parquet(out_dir / f"{name}.parquet", index=False)
    return tables
