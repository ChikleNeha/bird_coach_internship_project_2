"""One grammar note = one chunk (text for search + metadata for filtering)."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Chunk:
    note_id: str
    text: str
    meta: dict[str, Any]


def load_notes(path: Path) -> list[dict[str, Any]]:
    return json.loads(path.read_text(encoding="utf-8"))  # type: ignore[no-any-return]


def chunk_notes(notes: list[dict[str, Any]]) -> list[Chunk]:
    out = []
    for n in notes:
        text = " ".join([n["title"], n["rule"], " ".join(n["examples"]), n["l1_pitfall"], " ".join(n["socratic_prompts"]), n["skill_id"].replace("_", " ")])
        out.append(Chunk(n["note_id"], text, {"cefr_level": n["cefr_level"], "skill_id": n["skill_id"]}))
    return out
