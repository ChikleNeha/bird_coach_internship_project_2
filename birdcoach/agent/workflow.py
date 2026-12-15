"""Decoupled agent workflow: diagnose + RAG -> scene -> (reply -> guard -> evaluate -> hint ladder -> critic -> stream)."""
from __future__ import annotations

import asyncio
import re
import time
import uuid
from collections.abc import AsyncIterator, Callable
from datetime import datetime
from typing import Any

from pydantic import BaseModel

from birdcoach.agent.critic import CEFRGuardrailCritic
from birdcoach.agent.guards import AnswerLeakGuard, InjectionGuard
from birdcoach.agent.scenes import PRAISE, Beat, HintLadder, plan_session
from birdcoach.agent.schemas import Feedback, SessionState, TutorFrame
from birdcoach.agent.tools import (
    DiagnoseIn,
    DiagnoseTool,
    EvalIn,
    EvaluateReplyTool,
    SearchGrammarTool,
    SearchIn,
    to_targets,
)
from birdcoach.agent.tutor import SocraticTutor
from birdcoach.core.protocols import Message, ModelProvider, NullObserver, Observer, RetryPolicy

REDIRECT = "Let's keep going with the scene, please. "
END_REDIRECT = "Let's stop here. Goodbye!"


class ToolBudgetExceeded(RuntimeError):
    pass


class AgentWorkflow:
    """Provider- and tool-agnostic orchestration core: allow-listed tools with a per-turn step budget."""

    def __init__(self, provider: ModelProvider, tools: dict[str, Any], retry: RetryPolicy | None = None,
                 observer: Observer | None = None, max_steps: int = 8) -> None:
        self.provider, self.tools, self.retry = provider, tools, retry or RetryPolicy()
        self.obs: Observer = observer or NullObserver()
        self.max_steps, self._steps = max_steps, 0

    async def call_tool(self, name: str, args: BaseModel) -> Any:
        if name not in self.tools:
            raise KeyError(f"tool {name!r} not allow-listed")
        self._steps += 1
        if self._steps > self.max_steps:
            raise ToolBudgetExceeded(f"more than {self.max_steps} tool calls in one turn")
        t0 = time.perf_counter()
        out = await self.tools[name](args)
        self.obs.record("tool_call", tool=name, ms=round((time.perf_counter() - t0) * 1e3, 2))
        return out


ExerciseCallback = Callable[[SessionState, str, bool], None]


class BirdCoachWorkflow(AgentWorkflow):
    def __init__(self, provider: ModelProvider, tools: dict[str, Any], critic: CEFRGuardrailCritic, surface_forms: dict[str, set[str]],
                 on_exercise: ExerciseCallback | None = None, retry: RetryPolicy | None = None, observer: Observer | None = None,
                 max_steps: int = 8, max_chars: int = 400) -> None:
        super().__init__(provider, tools, retry, observer, max_steps)
        self.critic, self.guard, self.ladder = critic, InjectionGuard(max_chars), HintLadder()
        self.tutor = SocraticTutor(provider, critic, AnswerLeakGuard(), self.obs, self.retry.timeout_s, surface_forms)
        self.on_exercise = on_exercise

    # -- session ------------------------------------------------------------------------------------------
    async def start_session(self, user_id: str, cefr: str, now: datetime | None = None, scene_id: str = "cafe_london") -> SessionState:
        self._steps = 0
        diag, rag = await asyncio.gather(
            self.call_tool("diagnose_decaying_lexemes", DiagnoseIn(user_id=user_id, cefr_level=cefr, now=now)),
            self.call_tool("search_pedagogy_and_grammar_rag", SearchIn(query="prepositions present simple to be", cefr_max=cefr, k=3)))
        targets = to_targets(diag)[:5]
        if diag.skills:  # second, targeted search once we know the skills
            rag = await self.call_tool("search_pedagogy_and_grammar_rag", SearchIn(query=" ".join(diag.skills), cefr_max=cefr, skills=diag.skills, k=3))
        plan = plan_session(targets, cefr)  # picks the scene whose lines contain the target words (PRD: "a setting that fits the words")
        s = SessionState(uuid.uuid4().hex[:12], user_id, cefr, plan.scene_id, targets, rag.notes, max_turns=max(8, 4 * len(plan.beats)))
        s.beats, s.title, s.roleplay_words, s.lab_words = list(plan.beats), plan.title, list(plan.roleplay_words), list(plan.lab_words)
        s.plan = [b.line for b in s.beats]
        if "evaluate_reply" in self.tools and hasattr(self.tools["evaluate_reply"], "register"):
            self.tools["evaluate_reply"].register(s.session_id, s.beats)
        return s

    def _beat(self, s: SessionState) -> Beat:
        return s.beats[s.beat_idx]

    async def _note_title(self, s: SessionState, beat: Beat) -> str | None:
        if not beat.rule_note_skill:
            return None
        try:  # the gloss is optional enrichment: a missing/failed RAG tool must not break the turn
            out = await self.call_tool("search_pedagogy_and_grammar_rag", SearchIn(query=beat.rule_note_skill.replace("_", " "), cefr_max=s.cefr, skills=[beat.rule_note_skill], k=1))
        except (KeyError, ToolBudgetExceeded):
            return None
        return out.notes[0].title if out.notes else None

    # -- turns --------------------------------------------------------------------------------------------
    async def run_turn(self, s: SessionState, learner_text: str | None) -> AsyncIterator[TutorFrame]:
        t0 = time.perf_counter()
        self._steps = 0
        if s.ended:
            yield TutorFrame(type="error", text="session ended", ended=True)
            return
        req: dict[str, Any]
        feedback: Feedback | None = None
        forms: list[str] = []
        extra_allow: set[str] = set()
        if learner_text is None:
            req = {"kind": "scene", "cefr": s.cefr, "hint_level": 0, "safe_text": s.plan[0], "targets": [t.lemma for t in s.targets]}
        else:
            g = self.guard.check(learner_text)
            s.history.append(Message(role="user", content=self.guard.wrap(g.text)))
            beat = self._beat(s)
            extra_allow = set(re.findall(r"[a-z]+(?:'[a-z]+)?", g.text.lower().replace("’", "'")))  # hints may quote the learner
            if g.blocked:
                s.injection_count += 1
                self.obs.record("guard_block", reason=g.reason, count=s.injection_count)
                if s.injection_count >= 3:
                    s.ended = True
                    req = {"kind": "close", "cefr": s.cefr, "hint_level": 0, "safe_text": END_REDIRECT}
                else:
                    req = {"kind": "redirect", "cefr": s.cefr, "hint_level": 0, "safe_text": REDIRECT + s.plan[s.beat_idx]}
            elif beat.tests is None:  # the closing beat takes no answer
                s.ended = True
                req = {"kind": "close", "cefr": s.cefr, "hint_level": 0, "safe_text": "Goodbye!"}
            else:
                ev = await self.call_tool("evaluate_reply", EvalIn(session_id=s.session_id, beat_idx=s.beat_idx, learner_text=g.text))
                fb = ev.feedback
                if self.on_exercise and beat.tests:
                    self.on_exercise(s, beat.tests, fb.is_correct)
                if fb.is_correct:
                    s.attempts, s.error_streak = 0, 0
                    s.beat_idx += 1
                    praise = PRAISE["minor_slip"] if (fb.minor_slip and beat.id == "order") else PRAISE["ok"]
                    feedback = fb
                    req = {"kind": "scene", "cefr": s.cefr, "hint_level": 0, "safe_text": praise + s.plan[s.beat_idx],
                           "targets": [t.lemma for t in s.targets]}
                else:
                    s.attempts += 1
                    s.error_streak += 1
                    level = self.ladder.level(s.attempts, g.wants_answer, s.error_streak)
                    etype = fb.error_type or "form"
                    forms = [x for b2 in s.beats[s.beat_idx:] for x in HintLadder.correct_forms(b2)]  # never spoil this or any LATER beat
                    said = re.sub(r"[“”\"<>]", "", g.text)[:40].strip()
                    gloss: str | None
                    if level == 4:
                        s.beat_idx += 1
                        s.attempts = 0
                        forms = [x for b2 in s.beats[s.beat_idx:] for x in HintLadder.correct_forms(b2)]  # level 4 may reveal THIS answer only
                        text = f'Try this: "{beat.answer}" ' + s.plan[s.beat_idx]
                        gloss = beat.explain
                    else:
                        h = HintLadder.pick(beat, etype, level)
                        text, gloss = h.say.replace("{said}", said), h.why
                        if level == 3 and (title := await self._note_title(s, beat)):
                            gloss += f"  (Grammar note: {title})"
                    if s.error_streak >= 3 and s.targets and not s.swapped:
                        s.swapped.append(s.targets.pop().lemma)  # frustration loop: drop the hardest remaining target
                    feedback = Feedback(is_correct=False, error_type=etype, hint_level=level)
                    req = {"kind": "hint", "cefr": s.cefr, "hint_level": level, "error_type": etype, "safe_text": text, "gloss_en": gloss}
        turn, info = await self.tutor.render(s, req, feedback, forms, extra_allow)
        text = turn.utterance_es
        s.used_targets |= set(turn.target_lexemes_used)
        s.history.append(Message(role="assistant", content=text))
        s.turn_count += 1
        if s.beat_idx >= len(s.beats) - 1 and req["kind"] == "scene" and learner_text is not None or s.turn_count >= s.max_turns:
            s.ended = True
        first_ms: int | None = None
        for piece in text.split(" "):
            if first_ms is None:
                first_ms = int((time.perf_counter() - t0) * 1e3)
            yield TutorFrame(type="token", text=piece + " ")
            await asyncio.sleep(0)
        total = int((time.perf_counter() - t0) * 1e3)
        self.obs.record("turn", ms=total, first_token_ms=first_ms, fallback=info["fallback"], rewrites=info["rewrites"])
        beats = s.beats
        goal = None if s.ended else beats[min(s.beat_idx, len(beats) - 1)].goal
        yield TutorFrame(type="turn_end", text=text, feedback=turn.feedback, gloss_en=turn.gloss_en, ended=s.ended, goal=goal,
                         critic={"cefr_pass": info["cefr_pass"], "rewrites": info["rewrites"], "fallback": info["fallback"], "violations": info["violations"]},
                         latency_ms={"first_token": first_ms or 0, "total": total})


def build_tools(memory: Any, store: Any, retriever: Any, critic: CEFRGuardrailCritic, lex_meta: dict[str, tuple[str, str]]) -> dict[str, Any]:
    return {
        "diagnose_decaying_lexemes": DiagnoseTool(memory, store, lex_meta),
        "search_pedagogy_and_grammar_rag": SearchGrammarTool(retriever),
        "evaluate_reply": EvaluateReplyTool(critic.is_known_word),
    }
