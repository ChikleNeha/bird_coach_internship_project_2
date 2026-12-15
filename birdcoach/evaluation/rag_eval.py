"""Grammar RAG Recall@3 with a hybrid-weight table."""
from __future__ import annotations

import json

from birdcoach.config import get_settings
from birdcoach.rag.index import build_index
from birdcoach.rag.retriever import HybridRetriever


def recall_at_k(ret: HybridRetriever, rows: list[dict[str, str]], w: float, k: int = 3) -> float:
    hits = sum(any(n.note_id == r["gold"] for n in ret.search(r["query"], r["cefr_max"], (), k, w_dense=w)) for r in rows)
    return hits / len(rows)


def main() -> None:
    s = get_settings()
    rows = [json.loads(line) for line in (s.root / "eval_sets" / "rag_queries.jsonl").read_text().splitlines()]
    ret = HybridRetriever(build_index(s.grammar_path))
    table = {f"w_dense={w}": round(recall_at_k(ret, rows, w), 3) for w in (0.0, 0.3, 0.5, 0.6, 0.7, 1.0)}
    print(json.dumps({"n_queries": len(rows), "recall@3": table}, indent=2))
    (s.root / "reports" / "rag_eval.json").write_text(json.dumps({"n_queries": len(rows), "recall@3": table}, indent=2))


if __name__ == "__main__":
    main()
