"""Application context: loads the registry model, state store, RAG, critic and the workflow once at startup."""
from __future__ import annotations

import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

import pandas as pd

from birdcoach.agent.critic import CEFRGuardrailCritic
from birdcoach.agent.schemas import SessionState
from birdcoach.agent.workflow import BirdCoachWorkflow, build_tools
from birdcoach.config import Settings
from birdcoach.core.protocols import NullObserver
from birdcoach.data.seeds import lexicon_seeds
from birdcoach.models.dataset import load_split
from birdcoach.models.registry import ModelRegistry
from birdcoach.rag.index import build_index, load_index
from birdcoach.rag.retriever import HybridRetriever
from birdcoach.state.memory import BirdbrainMemory, Catalog, InteractionEvent
from birdcoach.state.store import StateStore


class RateLimiter:
    def __init__(self, per_min: int) -> None:
        self.per_min, self.hits = per_min, defaultdict(deque)  # type: ignore[var-annotated]

    def allow(self, key: str) -> bool:
        now, q = time.monotonic(), self.hits[key]
        while q and now - q[0] > 60:
            q.popleft()
        if len(q) >= self.per_min:
            return False
        q.append(now)
        return True


@dataclass
class AppContext:
    settings: Settings
    memory: BirdbrainMemory
    store: StateStore
    workflow: BirdCoachWorkflow
    retriever: HybridRetriever
    version: str
    sessions: dict[str, SessionState] = field(default_factory=dict)
    limiter: RateLimiter | None = None
    observer: Any = None


def build_context(settings: Settings, provider: Any = None, demo_rebase: bool = True) -> AppContext:
    from birdcoach.agent.providers.http import build_provider

    P = settings.processed_dir
    lm = ModelRegistry(settings.models_dir).load()
    catalog = Catalog.load(P)
    memory = BirdbrainMemory(lm.model, catalog, lm.version, lm.extras.get("centroids"))
    store = StateStore(memory)
    now = datetime.now(UTC)
    store.bootstrap(load_split(P, None), pd.read_parquet(P / "interaction_events.parquet", columns=["user_id", "lexeme_id", "ts", "correct"]),
                    pd.read_parquet(P / "learners.parquet"), demo_rebase_to=now if demo_rebase else None)
    cat = pd.read_parquet(P / "lexeme_catalog.parquet")
    meta = {str(r.lexeme_id): (str(r.pos), str(r.gender)) for r in cat.itertuples()}
    idx_path = settings.index_dir / "grammar_index.pkl"
    retriever = HybridRetriever(load_index(settings.index_dir) if idx_path.exists() else build_index(settings.grammar_path))
    critic = CEFRGuardrailCritic(settings.lexicon_dir)
    forms = {s.lemma: set(s.forms) for s in lexicon_seeds()}
    lemma_idx: dict[str, int] = {}
    for i, lem in enumerate(catalog.lemma):
        lemma_idx.setdefault(str(lem), i + 1)
    obs = NullObserver()
    ctx_holder: dict[str, AppContext] = {}

    def on_exercise(s: SessionState, lemma: str, correct: bool) -> None:
        if lemma in lemma_idx and store.get(s.user_id) is not None:
            store.step(s.user_id, InteractionEvent(lemma_idx[lemma], correct, datetime.now(UTC), error_streak=s.error_streak, pos_in_session=s.turn_count))

    prov = provider or build_provider(settings.llm_provider, settings.llm_api_key, settings.llm_model)
    from birdcoach.core.protocols import RetryPolicy

    wf = BirdCoachWorkflow(prov, build_tools(memory, store, retriever, critic, meta), critic, forms, on_exercise, RetryPolicy(2, settings.provider_timeout_s),
                           obs, settings.max_agent_steps, settings.max_learner_chars)
    ctx = AppContext(settings, memory, store, wf, retriever, lm.version, limiter=RateLimiter(settings.rate_limit_per_min), observer=obs)
    ctx_holder["ctx"] = ctx
    return ctx
