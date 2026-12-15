"""inference_profiler(): inference_mode + perf_counter_ns + peak-memory tracking."""
from __future__ import annotations

import contextlib
import time
import tracemalloc
from collections.abc import Iterator
from dataclasses import dataclass

import torch


@dataclass
class ProfileResult:
    elapsed_ms: float = 0.0
    peak_kb: float = 0.0


@contextlib.contextmanager
def inference_profiler(track_memory: bool = False) -> Iterator[ProfileResult]:
    res = ProfileResult()
    started_tm = False
    if track_memory and not tracemalloc.is_tracing():
        tracemalloc.start()
        started_tm = True
    t0 = time.perf_counter_ns()
    try:
        with torch.inference_mode():
            yield res
    finally:
        res.elapsed_ms = (time.perf_counter_ns() - t0) / 1e6
        if track_memory and tracemalloc.is_tracing():
            res.peak_kb = tracemalloc.get_traced_memory()[1] / 1024
            if started_tm:
                tracemalloc.stop()
