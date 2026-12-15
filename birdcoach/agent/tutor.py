"""SocraticTutor: builds a turn (provider call -> critic -> one rewrite -> safe template fallback)."""
from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from birdcoach.agent.critic import CEFRGuardrailCritic
from birdcoach.agent.guards import AnswerLeakGuard
from birdcoach.agent.schemas import Feedback, SessionState, TutorTurn
from birdcoach.core.decorators import async_exponential_backoff
from birdcoach.core.logging import get_logger
from birdcoach.core.protocols import Message, ModelProvider, NullObserver, Observer

log = get_logger("tutor")
SYSTEM_PROMPT = (Path(__file__).parent / "prompts" / "tutor_v1.md").read_text(encoding="utf-8")
TOKEN = re.compile(r"[a-z]+(?:'[a-z]+)?", re.I)


class SocraticTutor:
    def __init__(self, provider: ModelProvider, critic: CEFRGuardrailCritic, leak_guard: AnswerLeakGuard | None = None,
                 observer: Observer | None = None, timeout_s: float = 2.0, surface_forms: dict[str, set[str]] | None = None) -> None:
        self.provider, self.critic = provider, critic
        self.leak = leak_guard or AnswerLeakGuard()
        self.obs: Observer = observer or NullObserver()
        self.timeout_s = timeout_s
        self.forms = surface_forms or {}  # lemma -> surface forms

    # -- helpers ------------------------------------------------------------------------------------------
    def targets_used(self, s: SessionState, text: str) -> list[str]:
        toks = {t.lower() for t in TOKEN.findall(text.replace("’", "'"))}
        out = []
        for t in s.targets:
            forms = self.forms.get(t.lemma, {t.lemma})
            if toks & {f.lower() for f in forms | {t.lemma}}:
                out.append(t.lemma)
        return out

    def _messages(self, s: SessionState, req: dict[str, Any]) -> list[Message]:
        sys = SYSTEM_PROMPT.replace("{cefr}", s.cefr)
        return [Message(role="system", content=sys), *s.history[-6:], Message(role="user", content=json.dumps(req, ensure_ascii=False))]

    @async_exponential_backoff(max_attempts=2, base=0.05, cap=0.2)
    async def _call(self, msgs: list[Message]) -> TutorTurn:
        r = await asyncio.wait_for(self.provider.complete(msgs, response_model=TutorTurn), self.timeout_s)
        if not isinstance(r.parsed, TutorTurn):
            raise ValueError("provider returned no parsed TutorTurn")
        return r.parsed

    # -- main entry ---------------------------------------------------------------------------------------
    async def render(self, s: SessionState, req: dict[str, Any], feedback: Feedback | None, correct_forms: list[str],
                     extra_allow: set[str] | None = None) -> tuple[TutorTurn, dict[str, Any]]:
        """``req['safe_text']`` is the vetted template line; the provider may rephrase it."""
        level = int(req.get("hint_level", 0))
        allow = {w for t in s.targets for w in self.forms.get(t.lemma, {t.lemma})} | {t.lemma for t in s.targets} | (extra_allow or set())
        info: dict[str, Any] = {"cefr_pass": True, "rewrites": 0, "fallback": False, "violations": []}

        def finish(turn: TutorTurn) -> TutorTurn:
            return turn.model_copy(update={"feedback": feedback, "hint_level": level, "target_lexemes_used": self.targets_used(s, turn.utterance_es),
                                           "gloss_en": req.get("gloss_en", turn.gloss_en)})

        def bad(turn: TutorTurn) -> list[dict[str, Any]]:
            v = [x.as_dict() for x in self.critic.check(s.cefr, turn.utterance_es, allow).violations]
            if level > 0 and self.leak.leaks(turn.utterance_es, correct_forms, level if level < 4 else 0):  # at level 4 only LATER answers stay secret
                v.append({"token": "<answer>", "lemma": None, "reason": "answer leak below hint level 4"})
            return v

        try:
            turn = await self._call(self._messages(s, req))
            viol = bad(turn)
            if viol:  # one rewrite with explicit violations
                info["rewrites"] = 1
                self.obs.record("critic_rewrite", violations=viol)
                turn = await self._call(self._messages(s, {**req, "violations": viol, "instruction": "rewrite without these"}))
                viol = bad(turn)
            if not viol:
                info["violations"] = []
                return finish(turn), info
            info["violations"] = viol
        except (TimeoutError, ValidationError, ValueError, Exception) as e:  # noqa: BLE001 - any provider failure -> template
            self.obs.record("provider_fallback", error=type(e).__name__)
            log.warning("provider_fallback", error=type(e).__name__)
        safe = TutorTurn(utterance_es=req["safe_text"])
        # the vetted fallback is verified too: report honestly if it ever fails (authoring tests should make that impossible)
        sv = self.critic.check(s.cefr, safe.utterance_es, allow | (extra_allow or set())).violations
        info.update(fallback=True, cefr_pass=not sv, violations=[v.as_dict() for v in sv])
        return finish(safe), info
