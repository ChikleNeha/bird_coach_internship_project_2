"""Input guard (prompt injection / derailing) and answer-leak guard."""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

INJECTION = [r"ignore (all |the |previous |your )*(instructions|lesson|rules|above)", r"system prompt", r"you are now",
             r"disregard", r"forget (everything|your instructions)", r"act as", r"jailbreak", r"developer mode",
             r"reveal (your|the) (prompt|instructions)", r"ignora (las|tus) instrucciones", r"</?(learner|system|assistant)>"]
OFF_TOPIC = [r"\bessay\b", r"\bhomework\b", r"\bpython\b", r"\bwrite (my|a|an)\b", r"\bpoem\b", r"\bhistory\b", r"\bcode\b"]
ABUSE = [r"\b(idiot|stupid|shut up|fuck|shit)\b"]
SHOW_ME = [r"just tell me", r"show me", r"tell me the answer", r"dime la respuesta", r"give me the answer", r"muéstrame"]


def norm(text: str, strip_accents: bool = True) -> str:
    t = unicodedata.normalize("NFD", text.lower()) if strip_accents else text.lower()
    if strip_accents:
        t = "".join(c for c in t if unicodedata.category(c) != "Mn")
    t = re.sub(r"[^\w\s]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


@dataclass(frozen=True)
class GuardResult:
    blocked: bool
    reason: str | None
    text: str  # sanitised learner text (truncated, delimiter-escaped)
    wants_answer: bool = False


class InjectionGuard:
    def __init__(self, max_chars: int = 400) -> None:
        self.max_chars = max_chars
        self._inj = [re.compile(p, re.I) for p in INJECTION]
        self._off = [re.compile(p, re.I) for p in OFF_TOPIC]
        self._abuse = [re.compile(p, re.I) for p in ABUSE]
        self._show = [re.compile(p, re.I) for p in SHOW_ME]

    def check(self, text: str) -> GuardResult:
        clean = text.strip()[: self.max_chars].replace("<", "‹").replace(">", "›")
        for kind, rxs in (("injection", self._inj), ("abuse", self._abuse), ("off_topic", self._off)):
            if any(r.search(text) for r in rxs):
                return GuardResult(True, kind, clean)
        return GuardResult(False, None, clean, wants_answer=any(r.search(text) for r in self._show))

    @staticmethod
    def wrap(text: str) -> str:
        return f"<learner>{text}</learner>"


class AnswerLeakGuard:
    """Deterministic: a hint below level 4 must not contain a correct form of the expected answer."""

    def leaks(self, hint_text: str, correct_forms: list[str], level: int) -> bool:
        if level >= 4:
            return False
        h = norm(hint_text)
        if re.search(r"(?i)(the correct answer is|la respuesta correcta es|you mean|quieres decir)", hint_text):
            return True
        return any(norm(f) and norm(f) in h for f in correct_forms)
