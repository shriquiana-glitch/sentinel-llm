"""Fast tests for load generation, protocol validation and cost reconciliation."""

import random
from collections import Counter
from time import perf_counter

import httpx
import pytest
from qdrant_client import AsyncQdrantClient

from benchmarks.host import CHARGE
from benchmarks.run import percentiles, reconcile
from benchmarks.traffic import ANSWER, Result, consume, cycle
from sentinel_llm.application.cache import Lookup
from sentinel_llm.infrastructure.settings import Settings
from sentinel_llm.infrastructure.vector_cache import QdrantCache, SharedEmbeddings


def test_reproducible_mix_and_signed_paired_percentiles() -> None:
    plan = cycle(random.Random(2026))
    assert plan == cycle(random.Random(2026))
    assert plan[0] == "miss"
    assert Counter(plan) == {
        "hit": 3,
        "sse_hit": 1,
        "miss": 2,
        "sse_miss": 2,
        "attack": 1,
        "bypass": 1,
    }
    assert percentiles(list(range(-50, 50))) == {"p50": -1, "p95": 44, "p99": 48}


def test_cost_reconciliation_detects_cross_tenant_charges_and_wrong_call_count() -> None:
    baseline = {"team0": (1, CHARGE, 0), "team1": (1, CHARGE, 0)}
    after = {"team0": (2, 2 * CHARGE, 0), "team1": (2, CHARGE, 0)}
    items = [Result("miss", 0, 10), Result("sse_hit", 1, 3, 1), Result("attack", 1, 2)]
    totals = reconcile(baseline, after, 1, items, 2)
    assert totals["saved_fraction"] == 0.5
    with pytest.raises(RuntimeError, match="provider calls"):
        reconcile(baseline, after, 2, items, 2)
    misplaced = {"team0": after["team1"], "team1": after["team0"]}
    with pytest.raises(RuntimeError, match="Ledger mismatch"):
        reconcile(baseline, misplaced, 1, items, 2)


@pytest.mark.parametrize("tail", ["", "data: [DONE]\n\ndata: [DONE]\n\n", 'data: {"error":{}}\n\n'])
async def test_stream_checker_rejects_truncation_duplicate_done_and_errors(tail: str) -> None:
    event = 'data: {"choices":[{"delta":{"content":"' + ANSWER + '"}}]}\n\n'
    response = httpx.Response(200, headers={"content-type": "text/event-stream"}, text=event + tail)
    with pytest.raises(RuntimeError):
        await consume(response, perf_counter())


async def test_local_qdrant_reuses_slots_across_many_evictions() -> None:
    class Encoder:
        dimension = 2

        def encode(self, text: str) -> list[float]:
            return [1.0, 0.0] if text == "first" else [0.0, 1.0]

    config = Settings(cache_max_entries=3)
    embeddings = SharedEmbeddings(config.embedding_dir, Encoder())
    client = AsyncQdrantClient(":memory:")
    cache = QdrantCache(client, embeddings, config)
    try:
        await cache.initialize()
        identifiers: set[str] = set()
        for number in range(30):
            entry = await cache.lookup(str(number), "first")
            assert isinstance(entry, Lookup) and entry.answer is None
            await cache.store(entry, f"answer {number}")
            identifiers.update(cache._order)
        assert len(identifiers) == 3
        assert (await cache.lookup("26", "first")).answer is None
        assert (await cache.lookup("27", "first")).answer == "answer 27"
        assert (await cache.lookup("29", "first")).answer == "answer 29"
    finally:
        await client.close()
