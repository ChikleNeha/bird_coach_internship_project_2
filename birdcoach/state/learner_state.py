"""Immutable per-learner memory state (slots dataclass: no per-instance __dict__)."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

import numpy as np

CEFR = str  # "A1" | "A2" | "B1" | "B2"
STATE_DIM = 40


@dataclass(slots=True, frozen=True)
class LearnerState:
    user_id: str
    h: np.ndarray  # float32, shape (40,): GRU summary of the learner's whole history
    cefr: CEFR
    last_ts: datetime
    n_events: int
    lex_last_h: np.ndarray  # float64 [n_lex+1]: hours-since-epoch each lexeme was last seen (nan = never)
    lex_hist: np.ndarray  # float32 [n_lex+1, 2]: per-lexeme (n_correct, n_wrong) exposure counts


@dataclass(frozen=True)
class LearnerStateNoSlots:
    """Same fields without slots — only used to measure the memory saving (see scripts/memory_slots.py)."""

    user_id: str
    h: np.ndarray
    cefr: CEFR
    last_ts: datetime
    n_events: int
    lex_last_h: np.ndarray
    lex_hist: np.ndarray
