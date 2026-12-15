"""Per-learner sequence windows, padding/masks, length-bucketed sampler and a streaming batch generator."""
from __future__ import annotations

from collections.abc import Iterator, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from torch.utils.data import Dataset, Sampler

CONT_COLS = ["dt_feat", "lat_z", "hint_peek", "abandoned", "streak5", "pos_sess"]
BEHAVIOUR_IDX = [1, 2, 3, 4, 5]  # everything except dt_feat (zeroed for the "no behaviour" ablation)
ARRAY_COLS = ["lex", "skill", "fmt", "stype", "client", "correct", *CONT_COLS, "dt_h", "p_obs", "y_log2_h",
              "mask_h", "cold", "event_idx", "hc_f", "hw_f"]
CEFR_IDX = {"A1": 0, "A2": 1, "B1": 2, "B2": 3}


def _arrays(df: pd.DataFrame, start: int, stop: int) -> dict[str, np.ndarray]:
    return {c: df[c].to_numpy()[start:stop] for c in ARRAY_COLS}


def windows_from_frame(df: pd.DataFrame, max_len: int) -> list[dict[str, np.ndarray]]:
    """Cut each learner into windows of <= max_len events; consecutive windows overlap by one event so that every
    event after the first is a prediction target exactly once."""
    out: list[dict[str, np.ndarray]] = []
    uid = df["user_id"].to_numpy()
    cut = np.flatnonzero(uid[1:] != uid[:-1]) + 1
    bounds = np.concatenate([[0], cut, [len(df)]])
    cefr = df["cefr_level"].to_numpy()
    for a, b in zip(bounds[:-1], bounds[1:], strict=True):
        s = a
        while True:
            e = min(s + max_len, b)
            if e - s >= 2:
                w = _arrays(df, s, e)
                w["user_id"] = np.array([uid[a]])
                w["cefr"] = np.array([CEFR_IDX[str(cefr[a])]])
                out.append(w)
            if e >= b:
                break
            s = e - 1
    return out


class LearnerSequenceDataset(Dataset[dict[str, np.ndarray]]):
    def __init__(self, df: pd.DataFrame, max_len: int = 200) -> None:
        self.items = windows_from_frame(df, max_len)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> dict[str, np.ndarray]:
        return self.items[i]

    def lengths(self) -> list[int]:
        return [len(w["lex"]) for w in self.items]


class BucketBatchSampler(Sampler[list[int]]):
    """Batches of similar-length windows (sorted into buckets), batch order shuffled each epoch."""

    def __init__(self, lengths: Sequence[int], batch_size: int, shuffle: bool = True, seed: int = 7) -> None:
        self.lengths, self.bs, self.shuffle, self.seed, self.epoch = list(lengths), batch_size, shuffle, seed, 0

    def __iter__(self) -> Iterator[list[int]]:
        rng = np.random.default_rng(self.seed + self.epoch)
        self.epoch += 1
        idx = np.argsort(np.array(self.lengths) + (rng.random(len(self.lengths)) if self.shuffle else 0))
        batches = [idx[i:i + self.bs].tolist() for i in range(0, len(idx), self.bs)]
        if self.shuffle:
            rng.shuffle(batches)
        return iter(batches)

    def __len__(self) -> int:
        return (len(self.lengths) + self.bs - 1) // self.bs


def collate_padded(items: Sequence[dict[str, np.ndarray]]) -> dict[str, torch.Tensor]:
    """Pad to [B, T]. Inputs are steps 0..L-1; targets/queries are the *next* step (t+1), so the last real step has
    no target (mask 0) and padding contributes nothing."""
    B, lens = len(items), [len(w["lex"]) for w in items]
    T = max(lens)

    def pad(name: str, dtype: np.dtype, fill: float = 0) -> np.ndarray:
        a = np.full((B, T), fill, dtype=dtype)
        for i, w in enumerate(items):
            a[i, : lens[i]] = w[name]
        return a

    def shift(a: np.ndarray, fill: float = 0) -> np.ndarray:  # value at t+1 placed at t
        s = np.full_like(a, fill)
        s[:, :-1] = a[:, 1:]
        return s

    lex, skill, fmt = pad("lex", np.int64), pad("skill", np.int64), pad("fmt", np.int64)
    stype, client, correct = pad("stype", np.int64), pad("client", np.int64), pad("correct", np.float32)
    cont = np.stack([pad(c, np.float32) for c in CONT_COLS], -1)
    mask = np.zeros((B, T), dtype=np.float32)
    for i, n in enumerate(lens):
        mask[i, : n - 1] = 1.0
    dt_h = pad("dt_h", np.float32, -1.0)
    mask_h_cur = pad("mask_h", np.float32)
    y_h = np.nan_to_num(pad("y_log2_h", np.float32, 0.0))
    p_obs = np.nan_to_num(pad("p_obs", np.float32, 0.0))
    cold = pad("cold", np.float32)
    eidx = pad("event_idx", np.int64)
    return {
        "lex": torch.from_numpy(lex), "skill": torch.from_numpy(skill), "fmt": torch.from_numpy(fmt),
        "stype": torch.from_numpy(stype), "client": torch.from_numpy(client), "prev_correct": torch.from_numpy(correct),
        "cont": torch.from_numpy(cont), "lengths": torch.tensor(lens, dtype=torch.int64),
        "nlex": torch.from_numpy(shift(lex)), "nfmt": torch.from_numpy(shift(fmt)),
        "ndt": torch.from_numpy(shift(cont[..., 0])),
        "nhist": torch.from_numpy(np.stack([shift(pad("hc_f", np.float32)), shift(pad("hw_f", np.float32))], -1)),
        "y": torch.from_numpy(shift(correct)), "mask": torch.from_numpy(mask),
        "ndt_h": torch.from_numpy(shift(dt_h, -1.0)),
        "y_log2_h": torch.from_numpy(shift(y_h)),
        "mask_h": torch.from_numpy(shift(mask_h_cur) * mask),
        "p_obs": torch.from_numpy(shift(p_obs)), "ncold": torch.from_numpy(shift(cold)),
        "nevent_idx": torch.from_numpy(shift(eidx)),
        "cefr": torch.tensor([int(w["cefr"][0]) for w in items], dtype=torch.int64),
        "user_id": np.array([str(w["user_id"][0]) for w in items], dtype=object),  # type: ignore[dict-item]
    }


def load_split(processed_dir: Path, split: str | None) -> pd.DataFrame:
    parts = []
    for p in sorted((processed_dir / "sequences").glob("part-*.parquet")):
        df = pq.read_table(p).to_pandas()
        parts.append(df if split is None else df[df["split"] == split])
    out = pd.concat(parts, ignore_index=True)
    return out.sort_values(["user_id", "event_idx"], kind="stable").reset_index(drop=True)


def iter_sequence_batches(
    shard_paths: Sequence[Path], batch_size: int, split: str | None = None, max_len: int = 200
) -> Iterator[dict[str, torch.Tensor]]:
    """Stream padded batches from Parquet shards with bounded memory (``ParquetFile.iter_batches``).

    Learners are contiguous in each shard; a learner split across record batches is carried over.
    """
    buf: list[pd.DataFrame] = []
    pending: list[dict[str, np.ndarray]] = []

    def flush_users(frame: pd.DataFrame) -> None:
        if split is not None:
            frame = frame[frame["split"] == split]
        if len(frame):
            pending.extend(windows_from_frame(frame.reset_index(drop=True), max_len))

    for path in shard_paths:
        for rb in pq.ParquetFile(path).iter_batches(batch_size=20_000):
            chunk = rb.to_pandas()
            buf.append(chunk)
            frame = pd.concat(buf, ignore_index=True)
            last_user = frame["user_id"].iloc[-1]
            complete = frame[frame["user_id"] != last_user]
            buf = [frame[frame["user_id"] == last_user]]
            flush_users(complete)
            while len(pending) >= batch_size:
                yield collate_padded([pending.pop() for _ in range(batch_size)])
        if buf:  # a user never spans shards: flush at shard end
            flush_users(pd.concat(buf, ignore_index=True))
            buf = []
    while pending:
        n = min(batch_size, len(pending))
        yield collate_padded([pending.pop() for _ in range(n)])
