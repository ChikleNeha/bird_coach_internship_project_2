"""Offline providers: ``FakeProvider`` (scripted, for tests) and ``TemplateProvider`` (default, no network)."""
from __future__ import annotations

import json
from collections.abc import AsyncIterator, Callable, Sequence
from typing import Any

from pydantic import BaseModel

from birdcoach.agent.schemas import Feedback, TutorTurn
from birdcoach.core.protocols import Message, ProviderResponse, ToolSpec


def request_of(messages: Sequence[Message]) -> dict[str, Any]:
    return json.loads(messages[-1].content)  # type: ignore[no-any-return]


class TemplateProvider:
    """Deterministic 'LLM': returns the vetted ``safe_text`` from the request. Makes the whole stack run offline."""

    name = "template"

    async def complete(self, messages: Sequence[Message], *, tools: Sequence[ToolSpec] = (),
                       response_model: type[BaseModel] | None = None) -> ProviderResponse:
        r = request_of(messages)
        h = int(r.get("hint_level", 0))
        fb = Feedback(is_correct=False, error_type=r.get("error_type"), hint_level=h) if h else None
        turn = TutorTurn(utterance_es=r["safe_text"], gloss_en=r.get("gloss_en"), hint_level=h, feedback=fb)
        return ProviderResponse(turn.model_dump_json(), turn)

    async def stream(self, messages: Sequence[Message]) -> AsyncIterator[str]:
        yield request_of(messages)["safe_text"]


class FakeProvider:
    """Scripted responses: each item is a str (utterance), an Exception (raised), or ``fn(request) -> str``."""

    name = "fake"

    def __init__(self, script: list[str | Exception | Callable[[dict[str, Any]], str]], repeat_last: bool = True) -> None:
        self.script, self.calls, self.repeat_last = list(script), [], repeat_last

    async def complete(self, messages: Sequence[Message], *, tools: Sequence[ToolSpec] = (),
                       response_model: type[BaseModel] | None = None) -> ProviderResponse:
        req = request_of(messages)
        self.calls.append(req)
        item = self.script.pop(0) if len(self.script) > 1 or not self.repeat_last else self.script[0]
        if isinstance(item, Exception):
            raise item
        text = item(req) if callable(item) else item
        h = int(req.get("hint_level", 0))
        fb = Feedback(is_correct=False, error_type=req.get("error_type"), hint_level=h) if h else None
        turn = TutorTurn(utterance_es=text, gloss_en=req.get("gloss_en"), hint_level=h, feedback=fb)
        return ProviderResponse(turn.model_dump_json(), turn)

    async def stream(self, messages: Sequence[Message]) -> AsyncIterator[str]:
        yield "ok"
