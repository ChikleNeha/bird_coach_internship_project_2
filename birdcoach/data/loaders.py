"""Raw-file loaders with explicit Arrow dtypes and generator-based shard streaming.

``read_raw`` reads the three raw parquet tables. To use the *real* Duolingo data, convert the HLR csv.gz and the
SLAM es_en files into these same columns (``user_id, ts, lexeme_id, exercise_format, session_type, client, correct,
response_time_s, hlr_p_recall, hlr_delta_h``) — everything downstream is schema-driven.
"""
from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

EVENT_DTYPES = {
    "user_id": "string[pyarrow]", "lexeme_id": "string[pyarrow]", "exercise_format": "string[pyarrow]",
    "session_type": "string[pyarrow]", "client": "string[pyarrow]", "correct": "int8",
    "response_time_s": "float32", "hlr_p_recall": "float32", "hlr_delta_h": "float32",
}


def read_raw(raw_dir: Path) -> dict[str, pd.DataFrame]:
    ev = pd.read_parquet(raw_dir / "events_raw.parquet", dtype_backend="pyarrow")
    ev = ev.astype({k: v for k, v in EVENT_DTYPES.items() if k in ev.columns})
    # numpy-backed timestamps: Arrow-backed durations lose precision in total_seconds() beyond ~104 days (ns)
    ev["ts"] = pd.DatetimeIndex(ev["ts"].to_numpy()).tz_localize("UTC") if ev["ts"].dt.tz is None else (
        pd.DatetimeIndex(ev["ts"].astype("datetime64[us, UTC]")))
    return {
        "events_raw": ev,
        "learners_raw": pd.read_parquet(raw_dir / "learners_raw.parquet"),
        "lexeme_raw": pd.read_parquet(raw_dir / "lexeme_raw.parquet"),
    }


def iter_parquet_batches(path: Path, batch_size: int = 100_000) -> Iterator[pd.DataFrame]:
    """Stream a parquet file in record batches (bounded RAM)."""
    for rb in pq.ParquetFile(path).iter_batches(batch_size=batch_size):
        yield rb.to_pandas()
