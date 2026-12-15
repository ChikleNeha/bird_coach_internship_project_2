"""CEFR guardrail critic: lemma lexicon + blocked grammar patterns, one rewrite, then a safe template."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

LEVELS = ["A1", "A2", "B1", "B2"]
TOKEN = re.compile(r"[a-z]+(?:'[a-z]+)?", re.I)
NAMES = {"sun", "cafe", "london", "paris"}  # scene proper nouns


@dataclass(frozen=True)
class Violation:
    token: str
    lemma: str | None
    reason: str

    def as_dict(self) -> dict[str, Any]:
        return {"token": self.token, "lemma": self.lemma, "reason": self.reason}


@dataclass
class CriticResult:
    passed: bool
    violations: list[Violation] = field(default_factory=list)
    action: str = "pass"  # pass | rewrite | block

    def as_dict(self) -> dict[str, Any]:
        return {"pass": self.passed, "violations": [v.as_dict() for v in self.violations], "action": self.action}


class CEFRGuardrailCritic:
    def __init__(self, lexicon_dir: Path) -> None:
        self.lex: dict[str, tuple[str, int]] = {}
        for i, lv in enumerate(LEVELS):
            p = lexicon_dir / f"cefr_{lv.lower()}.txt"
            for line in p.read_text(encoding="utf-8").splitlines():
                if "\t" in line:
                    surf, lemma = line.split("\t")
                    if surf not in self.lex or self.lex[surf][1] > i:
                        self.lex[surf] = (lemma, i)
        raw = yaml.safe_load((lexicon_dir / "blocked_patterns.yaml").read_text(encoding="utf-8"))
        self.patterns = [(p["name"], p["levels"], p["reason"], re.compile(p["regex"], re.I)) for p in raw]

    def is_known_word(self, w: str) -> bool:
        return w.lower() in self.lex

    def check(self, cefr: str, draft: str, allow: set[str] | None = None) -> CriticResult:
        lvl = LEVELS.index(cefr)
        allow = {a.lower() for a in (allow or set())} | NAMES
        text = draft.lower().replace("’", "'")
        viol: list[Violation] = []
        seen: set[str] = set()

        def ok(tok: str) -> bool:
            return tok in allow or (tok in self.lex and self.lex[tok][1] <= lvl)

        for tok in TOKEN.findall(text):
            if ok(tok) or tok in seen:
                continue
            seen.add(tok)
            lemma = self.lex[tok][0] if tok in self.lex else None
            reason = None
            for _name, levels, why, rx in self.patterns:
                if cefr in levels and rx.fullmatch(tok):
                    reason = f"{why} blocked at {cefr}"
                    break
            if reason is None:
                reason = f"above level ({LEVELS[self.lex[tok][1]]})" if tok in self.lex else f"not in the {cefr} lexicon"
            viol.append(Violation(tok, lemma, reason))
        for _name, levels, why, rx in self.patterns:  # phrase-level structures (perfect tenses, que + subjunctive)
            if cefr not in levels:
                continue
            for m in rx.finditer(text):
                if " " in m.group(0) and m.group(0) not in seen:
                    seen.add(m.group(0))
                    viol.append(Violation(m.group(0), None, f"{why} blocked at {cefr}"))
        return CriticResult(not viol, viol, "pass" if not viol else "rewrite")
