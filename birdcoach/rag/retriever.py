"""Hybrid (dense cosine + BM25) retriever with CEFR / skill filtering and a TTL cache."""
from __future__ import annotations

import time
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict

from birdcoach.core.decorators import latency_budget_ms
from birdcoach.rag.index import GrammarIndex

LEVELS = ["A1", "A2", "B1", "B2"]


class GrammarNote(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    note_id: str
    score: float
    title: str
    rule: str
    l1_pitfall: str
    socratic_prompts: list[str]
    skill_id: str
    cefr_level: str
    examples: list[str] = []


class HybridRetriever:
    def __init__(self, index: GrammarIndex, w_dense: float = 0.6, ttl_s: float = 600.0) -> None:
        self.ix, self.w, self.ttl = index, w_dense, ttl_s
        self._cache: dict[tuple[Any, ...], tuple[float, list[GrammarNote]]] = {}
        self._by_id = {n["note_id"]: n for n in index.notes}

    def _scores(self, query: str, w: float) -> np.ndarray:
        d = self.ix.dense_scores(query)
        b = self.ix.bm25_scores(query)
        b = b / b.max() if b.max() > 0 else b
        return w * d + (1 - w) * b

    @latency_budget_ms(60)
    def search(self, query: str, cefr_max: str = "B2", skills: tuple[str, ...] = (), k: int = 3,
               w_dense: float | None = None) -> list[GrammarNote]:
        w = self.w if w_dense is None else w_dense
        key = (query, cefr_max, skills, k, w)
        hit = self._cache.get(key)
        if hit and time.monotonic() - hit[0] < self.ttl:
            return hit[1]
        s = self._scores(query, w)
        lim = LEVELS.index(cefr_max)
        for i, c in enumerate(self.ix.chunks):
            if LEVELS.index(c.meta["cefr_level"]) > lim:
                s[i] = -1.0  # never show notes above the learner's level
            elif c.meta["skill_id"] in skills:
                s[i] += 0.25  # skill boost
        top = np.argsort(-s)[:k]
        out = []
        for i in top:
            if s[i] < 0:
                continue
            n = self._by_id[self.ix.chunks[i].note_id]
            out.append(GrammarNote(note_id=n["note_id"], score=float(s[i]), title=n["title"], rule=n["rule"], l1_pitfall=n["l1_pitfall"],
                                   socratic_prompts=n["socratic_prompts"], skill_id=n["skill_id"], cefr_level=n["cefr_level"], examples=n["examples"]))
        self._cache[key] = (time.monotonic(), out)
        return out
