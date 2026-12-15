"""tracemalloc: 10k learner states with vs without __slots__ (the 40-D vector dominates; slots saves the per-instance dict)."""
import tracemalloc
from datetime import UTC, datetime

import numpy as np

from birdcoach.state.learner_state import LearnerState, LearnerStateNoSlots

now, h, last, hist = datetime.now(UTC), np.zeros(40, np.float32), np.zeros(1, np.float64), np.zeros((1, 2), np.float32)
for cls in (LearnerStateNoSlots, LearnerState):
    tracemalloc.start()
    objs = [cls(f"u{i}", h, "A1", now, 1, last, hist) for i in range(10_000)]
    cur, _ = tracemalloc.get_traced_memory(); tracemalloc.stop()
    print(f"{cls.__name__:22s} {cur / 1e6:6.2f} MB for 10k objects ({cur / 1e4:.0f} B each, shared arrays excluded)")
    del objs
