import asyncio
from collections.abc import AsyncIterator

import pytest
from fakeredis import FakeServer
from fakeredis.aioredis import FakeRedis
from redis.asyncio import Redis

from sentinel_llm.infrastructure.settings import Settings
from sentinel_llm.infrastructure.traffic import TrafficControl


@pytest.fixture
async def redis() -> AsyncIterator[Redis]:
    client = FakeRedis()
    try:
        yield client
    finally:
        await client.aclose()


async def test_fractional_refill_and_burst() -> None:
    now = 10.0
    limiter = TrafficControl(Settings(rate_capacity=2, rate_refill_per_s=0.5), clock=lambda: now)
    assert (await limiter.take("a")).remaining == 1
    assert (await limiter.take("a")).remaining == 0
    assert (await limiter.take("a")).retry_after == 2
    now += 1.25
    assert (await limiter.take("a")).retry_after == 1
    assert (await limiter.take("b")).remaining == 1
    now += 0.75
    assert (await limiter.take("a")).retry_after == 0
    now += 100
    assert (await limiter.take("a")).remaining == 1


async def test_atomic_bucket_across_workers(redis: Redis) -> None:
    config = Settings(rate_capacity=4, rate_refill_per_s=0.01)
    workers = [TrafficControl(config, redis), TrafficControl(config, redis)]
    limits = await asyncio.gather(*(workers[i % 2].take("shared") for i in range(20)))
    assert {item.backend for item in limits} == {"redis"}
    assert sorted(item.remaining for item in limits if not item.retry_after) == [0, 1, 2, 3]
    assert sum(item.retry_after > 0 for item in limits) == 16
    assert await redis.ttl("sentinel:v1:bucket:shared") > 0
    assert (await workers[1].take("other")).remaining == 3


async def test_redis_outage_uses_local_limit_and_recovers() -> None:
    server = FakeServer()
    server.connected = False
    client = FakeRedis(server=server)
    now = 10.0
    controls = TrafficControl(Settings(rate_capacity=1), client, clock=lambda: now)
    try:
        assert (await controls.take("user")).backend == "memory"
        assert (await controls.take("user")).retry_after == 1
        server.connected = True
        now += 6
        assert (await controls.take("user")).backend == "redis"
    finally:
        await client.aclose()


@pytest.mark.parametrize("remote", [False, True])
async def test_single_half_open_probe_and_stale_result(redis: Redis, remote: bool) -> None:
    config = Settings(breaker_failures=2, breaker_cooldown_s=0.2)
    controls = TrafficControl(config, redis if remote else None)
    worker = TrafficControl(config, redis) if remote else controls
    slow = await controls.acquire("a")
    assert slow.remote is remote
    for _ in range(2):
        permit = await controls.acquire("a")
        assert permit.state == "closed"
        await controls.finish(permit, "failure")
    await controls.finish(slow, "success")
    assert (await worker.acquire("a")).state == "open"
    assert (await worker.acquire("b")).state == "closed"
    await asyncio.sleep(0.25)
    probes = await asyncio.gather(controls.acquire("a"), worker.acquire("a"))
    assert all(p.state == "half-open" for p in probes)
    assert sum(p.retry_after == 0 for p in probes) == 1
    probe = next(p for p in probes if not p.retry_after)
    await controls.finish(probe, "success")
    assert (await worker.acquire("a")).state == "closed"


async def test_expired_probe_and_cancel_release() -> None:
    now = 1.0
    config = Settings(breaker_failures=1, breaker_cooldown_s=1, probe_lease_s=2)
    controls = TrafficControl(config, clock=lambda: now)
    await controls.finish(await controls.acquire("a"), "failure")
    now += 1
    stalled = await controls.acquire("a")
    assert stalled.state == "half-open"
    now += 3
    replacement = await controls.acquire("a")
    assert not replacement.retry_after
    await controls.finish(stalled, "success")
    assert (await controls.acquire("a")).retry_after
    await controls.finish(replacement, "cancel")
    assert (await controls.acquire("a")).state == "open"
