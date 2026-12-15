"""BirdbrainMemory: the MemoryModel implementation (diagnose + one-GRU-step update) over a lexeme catalog."""
from __future__ import annotations

import dataclasses
import json
import math
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from birdcoach.core.contexts import inference_profiler
from birdcoach.core.decorators import latency_budget_ms
from birdcoach.models.network import MiniBirdbrain
from birdcoach.state.learner_state import LearnerState

LEVELS = ["A1", "A2", "B1", "B2"]
ZPD_LO, ZPD_HI = 0.78, 0.82


@dataclass(frozen=True)
class LexemeDiagnosis:
    lexeme_id: str
    lemma: str
    skill: str
    cefr: str
    delta_t_h: float | None
    half_life_h: float | None
    p_now: float


@dataclass(frozen=True)
class Diagnosis:
    cefr_level: str
    decaying: list[LexemeDiagnosis]
    zpd_fill: list[LexemeDiagnosis]
    expected_success: float
    state_norm: float
    cold_start: bool
    model_version: str


@dataclass(frozen=True)
class InteractionEvent:
    lexeme_idx: int  # 1-based catalog index
    correct: bool
    ts: datetime
    fmt: int = 1
    stype: int = 1
    client: int = 1
    hesitation_z: float = 0.0
    error_streak: int = 0
    pos_in_session: int = 0


@dataclass
class Catalog:
    lexeme_id: np.ndarray
    lemma: np.ndarray
    skill_name: np.ndarray
    skill_idx: np.ndarray
    cefr_idx: np.ndarray
    zipf: np.ndarray
    surface: np.ndarray

    @property
    def n(self) -> int:
        return len(self.lexeme_id)

    @classmethod
    def load(cls, processed_dir: Path) -> Catalog:
        cat = pd.read_parquet(processed_dir / "lexeme_catalog.parquet")
        meta = json.loads((processed_dir / "meta.json").read_text())
        order = {lid: i for i, lid in enumerate(cat["lexeme_id"].astype(str))}
        assert all(meta["lex_index"][lid] == order[lid] + 1 for lid in order)
        sk = cat["grammar_skill_id"].astype(str).to_numpy()
        return cls(
            cat["lexeme_id"].astype(str).to_numpy(), cat["lemma"].astype(str).to_numpy(), sk,
            np.array([meta["skill_index"][s] for s in sk]),
            cat["cefr_level"].astype(str).map({lv: i for i, lv in enumerate(LEVELS)}).to_numpy(),
            cat["zipf_freq"].to_numpy(), cat["surface"].astype(str).to_numpy(),
        )

    @classmethod
    def synthetic(cls, n: int, seed: int = 0) -> Catalog:
        rng = np.random.default_rng(seed)
        return cls(np.array([f"x{i:05d}" for i in range(n)]), np.array([f"w{i}" for i in range(n)]),
                   np.array(["vocab_things"] * n), np.ones(n, dtype=int), rng.integers(0, 4, n),
                   rng.uniform(3, 6, n), np.array([f"w{i}" for i in range(n)]))


def _hours(ts: datetime) -> float:
    return ts.timestamp() / 3600.0


class BirdbrainMemory:
    """Implements the MemoryModel protocol."""

    def __init__(self, model: MiniBirdbrain, catalog: Catalog, version: str = "dev",
                 centroids: dict[str, list[float]] | None = None) -> None:
        self.model, self.catalog, self.version = model.eval(), catalog, version
        self.centroids = {k: np.asarray(v, dtype=np.float32) for k, v in (centroids or {}).items()}
        # A1 high-frequency fallback list for cold-start learners
        self._cold_order = np.lexsort((-catalog.zipf, catalog.cefr_idx))

    # -- state init ---------------------------------------------------------------------------------------
    def init_state(self, user_id: str, cefr: str, now: datetime) -> LearnerState:
        h = self.centroids.get(cefr, np.zeros(self.model.hidden, dtype=np.float32)).copy()
        return LearnerState(user_id, h, cefr, now, 0, np.full(self.catalog.n + 1, np.nan),
                            np.zeros((self.catalog.n + 1, 2), dtype=np.float32))

    # -- diagnosis ----------------------------------------------------------------------------------------
    @latency_budget_ms(20)
    def diagnose(self, state: LearnerState, now: datetime, k: int = 5, include_zpd_fill: bool = True) -> Diagnosis:
        cat, lvl = self.catalog, LEVELS.index(state.cefr)
        now_h = _hours(now)
        with inference_profiler():
            hist = torch.from_numpy(np.sqrt(state.lex_hist[1:] + 1.0) / 4.0)
            z = self.model.halflife_all(torch.from_numpy(state.h), hist).numpy().astype(np.float64)
        half_life = np.exp2(z)
        seen = ~np.isnan(state.lex_last_h[1:])
        dt = np.where(seen, now_h - state.lex_last_h[1:], np.nan)
        p_now = np.where(seen, np.exp2(-np.clip(dt, 0, None) / half_life), np.nan)
        eligible = cat.cefr_idx <= lvl
        norm = float(np.linalg.norm(state.h))

        def mk(i: int, p: float | None = None) -> LexemeDiagnosis:
            return LexemeDiagnosis(
                str(cat.lexeme_id[i]), str(cat.lemma[i]), str(cat.skill_name[i]), LEVELS[int(cat.cefr_idx[i])],
                None if not seen[i] else float(dt[i]), float(half_life[i]), float(p_now[i] if p is None else p))

        cold = state.n_events < 20 or not (seen & eligible).any()
        if cold:  # cold start: A1 high-frequency words at the ZPD default
            idx = [int(i) for i in self._cold_order if eligible[i]][:k]
            fill = [mk(i, 0.8) for i in idx]
            return Diagnosis(state.cefr, [], fill, 0.8, norm, True, self.version)

        cand = np.flatnonzero(seen & eligible & (p_now < 0.5))
        order = cand[np.argsort(p_now[cand])]  # most overdue first
        decaying_idx = [int(i) for i in order[: max(k, 1)]]
        easy_pool = np.flatnonzero(seen & eligible & (p_now >= 0.6))
        easy_pool = easy_pool[np.argsort(np.abs(p_now[easy_pool] - 0.95))]  # nearest to a comfortable 95%
        easy = [int(i) for i in easy_pool if int(i) not in decaying_idx]

        chosen_decay: list[int] = decaying_idx[:3]
        fill_idx: list[int] = []
        if include_zpd_fill:
            # largest decaying set whose expected success (with the best available easy words) stays >= 0.78
            for n_dec in range(min(len(decaying_idx), 3), -1, -1):
                n_fill = max(0, min(k, 5) - n_dec) if n_dec else min(k, 3)
                ids = decaying_idx[:n_dec] + easy[:n_fill]
                if ids and np.mean(p_now[ids]) >= ZPD_LO:
                    chosen_decay, fill_idx = decaying_idx[:n_dec], easy[:n_fill]
                    break
            else:
                chosen_decay, fill_idx = decaying_idx[:1], easy[:2]
        ids = chosen_decay + fill_idx
        exp = float(np.mean(p_now[ids])) if ids else 0.0
        return Diagnosis(state.cefr, [mk(i) for i in chosen_decay], [mk(i) for i in fill_idx], exp, norm, False, self.version)

    # -- state update -------------------------------------------------------------------------------------
    def step(self, state: LearnerState, event: InteractionEvent) -> LearnerState:
        i = event.lexeme_idx
        ev_h = _hours(event.ts)
        last = state.lex_last_h[i]
        dt_feat = math.log1p(24 * 365.0 if math.isnan(last) else max(ev_h - last, 0.0)) / 5.0
        peek = float(event.hesitation_z > 2.0 and event.correct)
        cont = [dt_feat, event.hesitation_z / 3.0, peek, 0.0, min(event.error_streak, 10) / 5.0,
                min(event.pos_in_session, 40) / 20.0]
        h_new = self.model.step_state(torch.from_numpy(state.h), i, int(self.catalog.skill_idx[i - 1]), event.fmt,
                                      event.stype, event.client, float(event.correct), cont)
        lex_last = state.lex_last_h.copy()
        lex_last[i] = ev_h
        hist = state.lex_hist.copy()
        hist[i, 0 if event.correct else 1] += 1.0
        return dataclasses.replace(state, h=h_new.numpy().astype(np.float32), last_ts=event.ts,
                                   n_events=state.n_events + 1, lex_last_h=lex_last, lex_hist=hist)


def utcnow() -> datetime:
    return datetime.now(UTC)
