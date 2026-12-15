"""StateStore: latest 40-D state per learner, O(1) reads through a TTL-LRU cache; bootstrap from history."""
from __future__ import annotations

import hashlib
from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from birdcoach.core.decorators import lru_state_cache
from birdcoach.models.dataset import BucketBatchSampler, LearnerSequenceDataset, collate_padded
from birdcoach.state.learner_state import LearnerState
from birdcoach.state.memory import LEVELS, BirdbrainMemory, InteractionEvent


class StateStore:
    def __init__(self, memory: BirdbrainMemory) -> None:
        self.memory = memory
        self._data: dict[str, LearnerState] = {}

    @lru_state_cache(maxsize=50_000, ttl_s=900)
    def get(self, user_id: str) -> LearnerState | None:
        return self._data.get(user_id)

    def put(self, state: LearnerState) -> None:
        self._data[state.user_id] = state
        self.get.invalidate(state.user_id)  # type: ignore[attr-defined]

    def get_or_init(self, user_id: str, cefr: str, now: datetime) -> LearnerState:
        st = self.get(user_id)
        if st is None:  # cold start: centroid of similar learners by placement level
            st = self.memory.init_state(user_id, cefr, now)
            self.put(st)
        return st

    def step(self, user_id: str, event: InteractionEvent) -> LearnerState:
        st = self._data[user_id]
        new = self.memory.step(st, event)
        self.put(new)
        return new

    def __len__(self) -> int:
        return len(self._data)

    def user_ids(self) -> list[str]:
        return list(self._data)

    def bootstrap(self, seq: pd.DataFrame, events: pd.DataFrame, learners: pd.DataFrame, max_len: int = 400,
                  demo_rebase_to: datetime | None = None) -> None:
        """Run the model over each learner's last ``max_len`` events to get h_t; rebuild per-lexeme last-seen.

        ``demo_rebase_to``: shift every learner's timeline so their last event is 12-96 h before this instant
        (the synthetic data lives in the past, so without this every word would look decayed).
        """
        model = self.memory.model
        tail = seq.groupby("user_id", sort=False).tail(max_len)
        ds = LearnerSequenceDataset(tail, max_len=max_len)
        ev = events[["user_id", "lexeme_id", "ts", "correct"]].copy()
        ev["user_id"], ev["lexeme_id"] = ev["user_id"].astype(str), ev["lexeme_id"].astype(str)
        lex_pos = {lid: i + 1 for i, lid in enumerate(self.memory.catalog.lexeme_id)}
        ev["lex"] = ev["lexeme_id"].map(lex_pos)
        ev["hours"] = ev["ts"].astype("int64") / 3.6e9 / 1e3 if ev["ts"].dtype.unit == "us" else ev["ts"].astype("int64") / 3.6e12
        last = ev.groupby(["user_id", "lex"]).agg(hours=("hours", "max"), n=("correct", "size"), nc=("correct", "sum")).reset_index()
        last_by_user = {u: g for u, g in last.groupby("user_id")}
        cefr = learners.set_index(learners["user_id"].astype(str))["cefr_level"].astype(str).to_dict()
        n_lex = self.memory.catalog.n
        count = tail.groupby("user_id", sort=False).size().to_dict()
        with torch.inference_mode():
            for b in DataLoader(ds, batch_sampler=BucketBatchSampler(ds.lengths(), 64, shuffle=False), collate_fn=collate_padded):
                h = model.encode(b)
                hv = h[torch.arange(h.shape[0]), b["lengths"] - 1].numpy().astype(np.float32)
                for j, uid in enumerate(b["user_id"]):
                    uid = str(uid)
                    g = last_by_user[uid]
                    arr = np.full(n_lex + 1, np.nan)
                    arr[g["lex"].to_numpy().astype(int)] = g["hours"].to_numpy()
                    hist = np.zeros((n_lex + 1, 2), dtype=np.float32)
                    hist[g["lex"].to_numpy().astype(int), 0] = g["nc"].to_numpy()
                    hist[g["lex"].to_numpy().astype(int), 1] = (g["n"] - g["nc"]).to_numpy()
                    last_h = np.nanmax(arr)
                    if demo_rebase_to is not None:
                        off = int(hashlib.md5(uid.encode()).hexdigest()[:6], 16) % 217 + 24
                        shift = _h(demo_rebase_to) - off - last_h
                        arr = arr + shift
                        last_h += shift
                    self._data[uid] = LearnerState(
                        uid, hv[j], cefr.get(uid, "A1"), datetime.fromtimestamp(last_h * 3600, tz=UTC),
                        int(count.get(uid, 0)), arr, hist)


def _h(ts: datetime) -> float:
    return ts.timestamp() / 3600.0


__all__ = ["StateStore", "LEVELS", "timedelta"]
