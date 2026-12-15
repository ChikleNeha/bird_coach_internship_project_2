"""The three agent tools, with strict Pydantic IO (extra='forbid')."""
from __future__ import annotations

import asyncio
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from birdcoach.agent.scenes import Beat, evaluate_reply
from birdcoach.agent.schemas import Feedback, TargetWord
from birdcoach.rag.retriever import GrammarNote, HybridRetriever
from birdcoach.state.memory import BirdbrainMemory
from birdcoach.state.store import StateStore


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class DiagnoseIn(_Strict):
    user_id: str
    k: int = Field(default=5, ge=1, le=8)
    include_zpd_fill: bool = True
    cefr_level: str = "A1"
    now: datetime | None = None


class TargetOut(_Strict):
    lexeme_id: str
    lemma: str
    p_now: float
    half_life_h: float | None
    delta_t_h: float | None
    pos: str
    gender: str


class DiagnoseOut(_Strict):
    cefr_level: str
    targets: list[TargetOut]
    skills: list[str]
    expected_success: float
    cold_start: bool
    n_decaying: int


class DiagnoseTool:
    name = "diagnose_decaying_lexemes"
    input_model = DiagnoseIn

    def __init__(self, memory: BirdbrainMemory, store: StateStore, lex_meta: dict[str, tuple[str, str]]) -> None:
        self.memory, self.store, self.meta = memory, store, lex_meta

    def _run(self, a: DiagnoseIn) -> DiagnoseOut:
        now = a.now or datetime.now(UTC)
        st = self.store.get_or_init(a.user_id, a.cefr_level, now)
        d = self.memory.diagnose(st, now, k=a.k, include_zpd_fill=a.include_zpd_fill)
        rows = [*d.decaying, *d.zpd_fill]
        out = [TargetOut(lexeme_id=x.lexeme_id, lemma=x.lemma, p_now=x.p_now, half_life_h=x.half_life_h, delta_t_h=x.delta_t_h,
                         pos=self.meta.get(x.lexeme_id, ("", "none"))[0], gender=self.meta.get(x.lexeme_id, ("", "none"))[1]) for x in rows]
        return DiagnoseOut(cefr_level=d.cefr_level, targets=out, skills=sorted({x.skill for x in rows}), expected_success=d.expected_success,
                           cold_start=d.cold_start, n_decaying=len(d.decaying))

    async def __call__(self, a: DiagnoseIn) -> DiagnoseOut:
        return await asyncio.to_thread(self._run, a)


class SearchIn(_Strict):
    query: str
    cefr_max: str = "A1"
    skills: list[str] = []
    k: int = Field(default=3, ge=1, le=5)


class SearchOut(_Strict):
    notes: list[GrammarNote]


class SearchGrammarTool:
    name = "search_pedagogy_and_grammar_rag"
    input_model = SearchIn

    def __init__(self, retriever: HybridRetriever) -> None:
        self.retriever = retriever

    async def __call__(self, a: SearchIn) -> SearchOut:
        return SearchOut(notes=await asyncio.to_thread(self.retriever.search, a.query, a.cefr_max, tuple(a.skills), a.k))


class EvalIn(_Strict):
    session_id: str
    beat_idx: int
    learner_text: str


class EvalOut(_Strict):
    feedback: Feedback


class EvaluateReplyTool:
    name = "evaluate_reply"
    input_model = EvalIn

    def __init__(self, is_known: Callable[[str], bool]) -> None:
        self.sessions: dict[str, list[Beat]] = {}  # the beats differ per session (scene + word-practice beats)
        self.is_known = is_known

    def register(self, session_id: str, beats: list[Beat]) -> None:
        self.sessions[session_id] = beats

    def forget(self, session_id: str) -> None:
        self.sessions.pop(session_id, None)

    async def __call__(self, a: EvalIn) -> EvalOut:
        return EvalOut(feedback=evaluate_reply(self.sessions[a.session_id][a.beat_idx], a.learner_text, self.is_known))


def to_targets(out: DiagnoseOut) -> list[TargetWord]:
    return [TargetWord(t.lexeme_id, t.lemma, t.p_now, t.half_life_h, t.delta_t_h, t.pos, t.gender) for t in out.targets]


__all__: list[Any] = ["DiagnoseTool", "SearchGrammarTool", "EvaluateReplyTool", "DiagnoseIn", "SearchIn", "EvalIn", "to_targets"]
