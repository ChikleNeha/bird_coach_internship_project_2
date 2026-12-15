"""Vendor adapters over plain httpx (no SDK). NOT exercised against live APIs in the build sandbox (no network/keys);
request shapes are unit-tested with ``httpx.MockTransport``."""
from __future__ import annotations

import json
import re
from collections.abc import AsyncIterator, Sequence
from typing import Any

import httpx
from pydantic import BaseModel

from birdcoach.core.decorators import ProviderRateLimit
from birdcoach.core.protocols import Message, ProviderResponse, ToolSpec

FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.M)


def parse_json_model(text: str, model: type[BaseModel] | None) -> BaseModel | None:
    if model is None:
        return None
    return model.model_validate_json(FENCE.sub("", text).strip())


class _HTTPProvider:
    name = "http"

    def __init__(self, api_key: str, model: str, transport: httpx.AsyncBaseTransport | None = None, timeout: float = 10.0) -> None:
        self.api_key, self.model = api_key, model
        self._client = httpx.AsyncClient(transport=transport, timeout=timeout)

    def _check(self, r: httpx.Response) -> None:
        if r.status_code == 429:
            raise ProviderRateLimit("rate limited")
        r.raise_for_status()

    async def stream(self, messages: Sequence[Message]) -> AsyncIterator[str]:
        r = await self.complete(messages)
        yield r.text


class AnthropicProvider(_HTTPProvider):
    name = "anthropic"
    url = "https://api.anthropic.com/v1/messages"

    def build_payload(self, messages: Sequence[Message]) -> dict[str, Any]:
        system = "\n".join(m.content for m in messages if m.role == "system")
        return {"model": self.model, "max_tokens": 400, "system": system,
                "messages": [{"role": m.role, "content": m.content} for m in messages if m.role != "system"]}

    async def complete(self, messages: Sequence[Message], *, tools: Sequence[ToolSpec] = (),
                       response_model: type[BaseModel] | None = None) -> ProviderResponse:
        r = await self._client.post(self.url, json=self.build_payload(messages),
                                    headers={"x-api-key": self.api_key, "anthropic-version": "2023-06-01"})
        self._check(r)
        text = "".join(b.get("text", "") for b in r.json()["content"])
        return ProviderResponse(text, parse_json_model(text, response_model))


class OpenAIProvider(_HTTPProvider):
    name = "openai"
    url = "https://api.openai.com/v1/chat/completions"

    def build_payload(self, messages: Sequence[Message]) -> dict[str, Any]:
        return {"model": self.model, "response_format": {"type": "json_object"},
                "messages": [m.model_dump() for m in messages]}

    async def complete(self, messages: Sequence[Message], *, tools: Sequence[ToolSpec] = (),
                       response_model: type[BaseModel] | None = None) -> ProviderResponse:
        r = await self._client.post(self.url, json=self.build_payload(messages), headers={"Authorization": f"Bearer {self.api_key}"})
        self._check(r)
        text = r.json()["choices"][0]["message"]["content"]
        return ProviderResponse(text, parse_json_model(text, response_model))


class OllamaProvider(_HTTPProvider):
    name = "ollama"
    url = "http://localhost:11434/api/chat"

    async def complete(self, messages: Sequence[Message], *, tools: Sequence[ToolSpec] = (),
                       response_model: type[BaseModel] | None = None) -> ProviderResponse:
        r = await self._client.post(self.url, json={"model": self.model, "stream": False, "format": "json",
                                                    "messages": [m.model_dump() for m in messages]})
        self._check(r)
        text = r.json()["message"]["content"]
        return ProviderResponse(text, parse_json_model(text, response_model))


def build_provider(name: str, api_key: str = "", model: str = "") -> Any:
    from birdcoach.agent.providers.fake import FakeProvider, TemplateProvider

    if name in ("template", ""):
        return TemplateProvider()
    if name == "fake":
        return FakeProvider(["Hola."])
    if name == "anthropic":
        return AnthropicProvider(api_key, model or "claude-sonnet-4-6")
    if name == "openai":
        return OpenAIProvider(api_key, model or "gpt-4o-mini")
    if name == "ollama":
        return OllamaProvider("", model or "llama3.1")
    raise ValueError(f"unknown provider {name}")


__all__ = ["AnthropicProvider", "OpenAIProvider", "OllamaProvider", "build_provider", "json"]
