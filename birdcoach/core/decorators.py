"""Latency budgets, async retry/backoff and a TTL-LRU state cache."""
from __future__ import annotations

import asyncio
import functools
import inspect
import random
import time
from collections import OrderedDict
from collections.abc import Awaitable, Callable
from typing import Any, ParamSpec, TypeVar

from birdcoach.core.logging import get_logger

P = ParamSpec("P")
R = TypeVar("R")
log = get_logger("decorators")

BUDGET_EXCEEDED_COUNTER: dict[str, int] = {}


class LatencyBudgetExceeded(RuntimeError):
    pass


class ProviderRateLimit(RuntimeError):
    pass


def latency_budget_ms(budget_ms: float, *, hard: bool = False) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Warn (and count) when a call exceeds ``budget_ms``; raise if ``hard``. Works for sync + async."""

    def _check(name: str, started_ns: int) -> None:
        elapsed = (time.perf_counter_ns() - started_ns) / 1e6
        if elapsed > budget_ms:
            BUDGET_EXCEEDED_COUNTER[name] = BUDGET_EXCEEDED_COUNTER.get(name, 0) + 1
            log.warning("latency_budget_exceeded", fn=name, elapsed_ms=round(elapsed, 2), budget_ms=budget_ms)
            if hard:
                raise LatencyBudgetExceeded(f"{name}: {elapsed:.1f}ms > {budget_ms}ms")

    def deco(fn: Callable[P, R]) -> Callable[P, R]:
        if inspect.iscoroutinefunction(fn):

            @functools.wraps(fn)
            async def awrapper(*args: P.args, **kwargs: P.kwargs) -> Any:
                t0 = time.perf_counter_ns()
                try:
                    return await fn(*args, **kwargs)
                finally:
                    _check(fn.__qualname__, t0)

            return awrapper  # type: ignore[return-value]

        @functools.wraps(fn)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            t0 = time.perf_counter_ns()
            try:
                return fn(*args, **kwargs)
            finally:
                _check(fn.__qualname__, t0)

        return wrapper

    return deco


def async_exponential_backoff(
    *,
    max_attempts: int = 4,
    base: float = 0.25,
    cap: float = 4.0,
    jitter: bool = True,
    retry_on: tuple[type[BaseException], ...] = (TimeoutError, ProviderRateLimit),
) -> Callable[[Callable[P, Awaitable[R]]], Callable[P, Awaitable[R]]]:
    def deco(fn: Callable[P, Awaitable[R]]) -> Callable[P, Awaitable[R]]:
        @functools.wraps(fn)
        async def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            for attempt in range(1, max_attempts + 1):
                try:
                    return await fn(*args, **kwargs)
                except retry_on:
                    if attempt == max_attempts:
                        raise
                    delay = min(cap, base * 2 ** (attempt - 1))
                    if jitter:
                        delay = random.uniform(0, delay)
                    await asyncio.sleep(delay)
            raise AssertionError("unreachable")

        return wrapper

    return deco


def lru_state_cache(maxsize: int = 50_000, ttl_s: float = 900.0) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """LRU+TTL cache keyed by the first positional arg after ``self`` (user_id).

    Exposes ``cache_info()`` and ``invalidate(user_id)`` on the wrapped function.
    """

    def deco(fn: Callable[..., Any]) -> Callable[..., Any]:
        store: OrderedDict[Any, tuple[float, Any]] = OrderedDict()
        stats = {"hits": 0, "misses": 0}

        @functools.wraps(fn)
        def wrapper(self: Any, user_id: str, *args: Any, **kwargs: Any) -> Any:
            now = time.monotonic()
            hit = store.get(user_id)
            if hit is not None and now - hit[0] <= ttl_s:
                store.move_to_end(user_id)
                stats["hits"] += 1
                return hit[1]
            stats["misses"] += 1
            value = fn(self, user_id, *args, **kwargs)
            store[user_id] = (now, value)
            store.move_to_end(user_id)
            while len(store) > maxsize:
                store.popitem(last=False)
            return value

        def cache_info() -> dict[str, int]:
            return {"hits": stats["hits"], "misses": stats["misses"], "size": len(store), "maxsize": maxsize}

        wrapper.cache_info = cache_info  # type: ignore[attr-defined]
        wrapper.invalidate = lambda user_id: store.pop(user_id, None)  # type: ignore[attr-defined]
        wrapper.cache_clear = store.clear  # type: ignore[attr-defined]
        return wrapper

    return deco
