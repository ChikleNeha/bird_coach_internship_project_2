"""Structural contracts. The workflow depends only on these, never on a vendor SDK."""
from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal, Protocol, TypeVar

from pydantic import BaseModel

InT = TypeVar("InT", bound=BaseModel, contravariant=True)
OutT = TypeVar("OutT", bound=BaseModel, covariant=True)


class Message(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class ToolSpec(BaseModel):
    name: str
    description: str
    schema_: dict[str, Any] = {}


@dataclass
class ProviderResponse:
    text: str
    parsed: BaseModel | None = None


class ModelProvider(Protocol):
    async def complete(self, messages: Sequence[Message], *, tools: Sequence[ToolSpec] = (),
                       response_model: type[BaseModel] | None = None) -> ProviderResponse: ...

    def stream(self, messages: Sequence[Message]) -> AsyncIterator[str]: ...


class MemoryModel(Protocol):
    def diagnose(self, state: Any, now: datetime, k: int = 5, include_zpd_fill: bool = True) -> Any: ...
    def step(self, state: Any, event: Any) -> Any: ...


class Retriever(Protocol):
    def search(self, query: str, cefr_max: str = ..., skills: tuple[str, ...] = ..., k: int = ...) -> list[Any]: ...


class Tool(Protocol[InT, OutT]):
    name: str
    input_model: type[InT]

    async def __call__(self, args: InT) -> OutT: ...


class Observer(Protocol):
    def record(self, event: str, **fields: Any) -> None: ...


@dataclass(frozen=True)
class RetryPolicy:
    max_attempts: int = 2
    timeout_s: float = 2.0


class NullObserver:
    def __init__(self) -> None:
        self.events: list[tuple[str, dict[str, Any]]] = []

    def record(self, event: str, **fields: Any) -> None:
        self.events.append((event, fields))
