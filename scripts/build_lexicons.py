"""Write artifacts/lexicons/cefr_{a1..b2}.txt (``surface<TAB>lemma``) + blocked_patterns.yaml from the seeds."""
from __future__ import annotations

from pathlib import Path

from birdcoach.config import get_settings
from birdcoach.data.seeds import LEVELS, lexicon_seeds

BLOCKED = """\
# Grammar structures blocked below a level. `levels` = levels at which the pattern is NOT allowed.
- name: present_perfect
  levels: [A1, A2]
  reason: "Tense=Perf (present perfect)"
  regex: "\\\\b(have|has)\\\\s+(been|had|done|gone|made|seen|\\\\w+ed|\\\\w+en)\\\\b"
- name: past_perfect
  levels: [A1, A2, B1]
  reason: "Tense=Pqp (past perfect)"
  regex: "\\\\bhad\\\\s+(been|done|gone|made|seen|\\\\w+ed|\\\\w+en)\\\\b"
- name: conditional
  levels: [A1, A2]
  reason: "Mood=Cnd (would / conditional)"
  regex: "\\\\bwould\\\\b"
- name: second_conditional
  levels: [A1, A2, B1]
  reason: "second/third conditional (if + past, would)"
  regex: "\\\\bif\\\\s+\\\\w+\\\\s+(were|had|\\\\w+ed)\\\\b"
- name: passive
  levels: [A1]
  reason: "Voice=Pass (passive)"
  regex: "\\\\b(is|are|was|were)\\\\s+\\\\w+ed\\\\b"
"""


def main() -> None:
    d = get_settings().lexicon_dir
    d.mkdir(parents=True, exist_ok=True)
    by_level: dict[str, set[tuple[str, str]]] = {lv: set() for lv in LEVELS}
    for s in lexicon_seeds():
        for f in s.forms:
            by_level[s.level].add((f.lower(), s.lemma))
    for lv in LEVELS:
        lines = sorted(f"{a}\t{b}" for a, b in by_level[lv])
        Path(d / f"cefr_{lv.lower()}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (d / "blocked_patterns.yaml").write_text(BLOCKED, encoding="utf-8")
    print({lv: len(v) for lv, v in by_level.items()})


if __name__ == "__main__":
    main()
