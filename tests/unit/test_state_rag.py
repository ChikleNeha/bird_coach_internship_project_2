import sys
import time
from datetime import UTC, datetime, timedelta

import numpy as np
import torch

from birdcoach.core.decorators import async_exponential_backoff, latency_budget_ms, lru_state_cache
from birdcoach.models.network import MiniBirdbrain
from birdcoach.state.learner_state import LearnerState, LearnerStateNoSlots
from birdcoach.state.memory import BirdbrainMemory, Catalog, InteractionEvent

NOW = datetime(2026, 12, 7, 18, 30, tzinfo=UTC)


def mem(n=60):
    torch.manual_seed(1)
    return BirdbrainMemory(MiniBirdbrain(n, 5).eval(), Catalog.synthetic(n))


def state(n=60, seen=None, n_events=100, cefr="B2"):
    last = np.full(n + 1, np.nan)
    for i, hrs in (seen or {}).items():
        last[i] = NOW.timestamp() / 3600 - hrs
    return LearnerState("u", np.random.default_rng(0).normal(size=40).astype(np.float32), cefr, NOW, n_events, last, np.ones((n + 1, 2), np.float32))


def test_slots_dataclass_has_no_dict_and_is_smaller():
    a = state()
    b = LearnerStateNoSlots("u", a.h, "B2", NOW, 1, a.lex_last_h, a.lex_hist)
    assert not hasattr(a, "__dict__") and hasattr(b, "__dict__")
    assert sys.getsizeof(a) < sys.getsizeof(b) + sys.getsizeof(b.__dict__)


def test_diagnose_orders_by_overdue_and_respects_level():
    m = mem()
    st = state(seen={i: 24.0 * (i % 7 + 1) for i in range(1, 50)})
    d = m.diagnose(st, NOW, k=5)
    ps = [x.p_now for x in d.decaying]
    assert ps == sorted(ps) and all(p < 0.5 for p in ps)
    low = m.diagnose(state(seen={i: 100.0 for i in range(1, 50)}, cefr="A1"), NOW)
    lvl = {"A1": 0}
    assert all(x.cefr == "A1" for x in low.decaying + low.zpd_fill) and lvl


def test_cold_start_defaults():
    d = mem().diagnose(state(n_events=3, seen={}), NOW)
    assert d.cold_start and d.expected_success == 0.8 and len(d.zpd_fill) > 0 and not d.decaying


def test_step_updates_state_immutably():
    m = mem()
    st = state()
    new = m.step(st, InteractionEvent(5, True, NOW + timedelta(minutes=1)))
    assert new.n_events == st.n_events + 1 and not np.allclose(new.h, st.h)
    assert np.isnan(st.lex_last_h[5]) and not np.isnan(new.lex_last_h[5]) and new.lex_hist[5, 0] == 2


def test_latency_p95_with_2000_words():
    n = 2000
    m = mem(n)
    st = state(n, seen={i: float(1 + i % 300) for i in range(1, n)})
    for _ in range(5):
        m.diagnose(st, NOW)
    t = []
    for _ in range(100):
        t0 = time.perf_counter(); m.diagnose(st, NOW); t.append((time.perf_counter() - t0) * 1e3)
    assert np.quantile(t, 0.95) < 20.0


def test_lru_ttl_cache_hits_and_invalidate():
    class S:
        calls = 0

        @lru_state_cache(maxsize=2, ttl_s=60)
        def get(self, uid):
            S.calls += 1
            return uid

    s = S()
    s.get("a"); s.get("a"); s.get("b"); s.get("c")  # evicts a
    s.get("a")
    assert S.calls == 4 and S.get.cache_info()["hits"] == 1
    S.get.invalidate("a"); s.get("a")
    assert S.calls == 5


async def test_backoff_retries_then_raises():
    n = {"c": 0}

    @async_exponential_backoff(max_attempts=3, base=0.001, jitter=False)
    async def flaky():
        n["c"] += 1
        raise TimeoutError

    try:
        await flaky()
    except TimeoutError:
        pass
    assert n["c"] == 3


def test_latency_budget_counts_overruns():
    from birdcoach.core.decorators import BUDGET_EXCEEDED_COUNTER

    @latency_budget_ms(1)
    def slow():
        time.sleep(0.01)

    slow()
    assert BUDGET_EXCEEDED_COUNTER[slow.__wrapped__.__qualname__] >= 1


def test_rag_level_filter_and_skill_boost(have_artifacts, settings):
    from birdcoach.rag.index import load_index
    from birdcoach.rag.retriever import HybridRetriever

    r = HybridRetriever(load_index(settings.index_dir))
    a1 = r.search("if I had time I would travel conditional", "A1", k=5)
    assert all(n.cefr_level == "A1" for n in a1)  # never above the learner's level
    top = r.search("zzz qqq", "B2", ("past_simple",), k=1)[0]
    assert top.skill_id == "past_simple"
    assert r.search("am is are verb be", "A1", k=1)[0].skill_id == "to_be"
