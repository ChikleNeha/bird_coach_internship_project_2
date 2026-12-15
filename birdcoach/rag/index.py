"""Build/save/load the grammar index (FAISS IndexFlatIP when available, numpy otherwise) + BM25."""
from __future__ import annotations

import pickle
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from rank_bm25 import BM25Okapi

from birdcoach.config import get_settings
from birdcoach.rag.chunker import Chunk, chunk_notes, load_notes
from birdcoach.rag.embedder import Embedder, TfidfEmbedder

try:  # optional
    import faiss  # type: ignore[import-untyped]
except Exception:  # pragma: no cover
    faiss = None

TOKEN = re.compile(r"[a-záéíóúüñ]+", re.I)


def tokenize(text: str) -> list[str]:
    return [t.lower() for t in TOKEN.findall(text)]


@dataclass
class GrammarIndex:
    notes: list[dict[str, Any]]
    chunks: list[Chunk]
    embedder: Embedder
    matrix: np.ndarray
    bm25: BM25Okapi

    def dense_scores(self, query: str) -> np.ndarray:
        q = self.embedder.encode([query])
        fx = self.__dict__.get("_faiss_index")
        if faiss is not None and fx is None:  # built once, lazily, never pickled
            fx = faiss.IndexFlatIP(self.matrix.shape[1])
            fx.add(self.matrix)
            self.__dict__["_faiss_index"] = fx
        if fx is not None:
            scores, ids = fx.search(q, len(self.chunks))
            out = np.zeros(len(self.chunks), dtype=np.float32)
            out[ids[0]] = scores[0]
            return out
        return (self.matrix @ q[0]).astype(np.float32)

    def __getstate__(self) -> dict[str, Any]:
        d = dict(self.__dict__)
        d.pop("_faiss_index", None)
        return d

    def bm25_scores(self, query: str) -> np.ndarray:
        return np.asarray(self.bm25.get_scores(tokenize(query)), dtype=np.float32)


def build_index(notes_path: Path, embedder: Embedder | None = None) -> GrammarIndex:
    notes = load_notes(notes_path)
    chunks = chunk_notes(notes)
    emb = (embedder or TfidfEmbedder()).fit([c.text for c in chunks])
    return GrammarIndex(notes, chunks, emb, emb.encode([c.text for c in chunks]), BM25Okapi([tokenize(c.text) for c in chunks]))


def save_index(ix: GrammarIndex, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "grammar_index.pkl", "wb") as f:
        pickle.dump(ix, f)


def load_index(out_dir: Path) -> GrammarIndex:
    with open(out_dir / "grammar_index.pkl", "rb") as f:
        return pickle.load(f)  # noqa: S301 - local trusted artifact


def main() -> None:
    from birdcoach.rag import index as mod  # so pickled classes live in birdcoach.rag.index, not __main__

    s = get_settings()
    ix = mod.build_index(s.grammar_path)
    mod.save_index(ix, s.index_dir)
    print(f"indexed {len(ix.chunks)} notes -> {s.index_dir} (faiss={'yes' if faiss else 'no'})")


if __name__ == "__main__":
    main()
