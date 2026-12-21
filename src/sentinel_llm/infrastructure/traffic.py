"""Atomic Redis control state with process-local recovery for development."""

import math
from collections import OrderedDict
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from time import monotonic
from typing import cast

import structlog
from redis.asyncio import Redis
from redis.asyncio.retry import Retry
from redis.backoff import NoBackoff
from redis.exceptions import RedisError

from sentinel_llm.application.traffic import Limit, Outcome, Permit, State
from sentinel_llm.infrastructure.settings import Settings

# Redis time avoids clock skew between workers. All mutations happen inside one EVAL.
_BUCKET = """
local t = redis.call('TIME')
local now = tonumber(t[1]) + tonumber(t[2])/1000000
local cap, rate = tonumber(ARGV[1]), tonumber(ARGV[2])
local row = redis.call('HMGET', KEYS[1], 'tokens', 'at')
local balance = tonumber(row[1]) or cap
local at = tonumber(row[2]) or now
balance = math.min(cap, balance + math.max(0, now-at)*rate)
local retry = 0
if balance >= 1 then
    balance = balance-1
else
    retry = math.ceil((1-balance)/rate)
end
redis.call('HSET', KEYS[1], 'tokens', tostring(balance), 'at', tostring(math.max(now,at)))
redis.call('EXPIRE', KEYS[1], math.max(1,math.ceil(cap/rate)))
return {math.floor(balance), retry}
"""

# A generation change invalidates late completions from before a trip or an expired probe.
_CIRCUIT = """
local t = redis.call('TIME')
local now = tonumber(t[1]) + tonumber(t[2])/1000000
local row = redis.call('HMGET', KEYS[1], 'mode', 'generation', 'failures', 'deadline')
local mode, gen = tonumber(row[1]) or 0, tonumber(row[2]) or 0
local failures, deadline = tonumber(row[3]) or 0, tonumber(row[4]) or 0
local op, version = ARGV[1], tonumber(ARGV[2])
local threshold, cooldown, lease = tonumber(ARGV[3]), tonumber(ARGV[4]), tonumber(ARGV[5])
if op == 'acquire' then
    if mode == 0 then return {gen, 0, 0} end
    if now < deadline then return {gen, mode, math.ceil(deadline-now)} end
    mode, gen, deadline = 2, gen+1, now+lease
elseif gen ~= version then
    return {gen, mode, 0}
elseif op == 'success' then
    if mode == 2 then gen = gen+1 end
    mode, failures, deadline = 0, 0, 0
else
    if op == 'failure' then failures = failures+1 end
    if mode == 2 or failures >= threshold then
        mode, gen, deadline = 1, gen+1, now+cooldown
    end
end
redis.call('HSET', KEYS[1], 'mode', mode, 'generation', gen, 'failures', failures,
           'deadline', tostring(deadline))
return {gen, mode, 0}
"""
_STATES: tuple[State, ...] = ("closed", "open", "half-open")


@dataclass(slots=True)
class _Circuit:
    state: State = "closed"
    generation: int = 0
    failures: int = 0
    deadline: float = 0


class TrafficControl:
    """Local updates contain no await, so each is atomic on the application's event loop."""

    def __init__(
        self, config: Settings, redis: Redis | None = None, clock: Callable[[], float] = monotonic
    ) -> None:
        self.config = config
        self.redis = redis
        self.clock = clock
        self._resume = 0.0
        self._balances: OrderedDict[str, tuple[float, float]] = OrderedDict()
        self._circuits: dict[str, _Circuit] = {}

    async def _eval(self, script: str, key: str, *args: str | int | float) -> list[int] | None:
        if self.redis is None or self.clock() < self._resume:
            return None
        try:
            # redis-py shares its EVAL annotation with the synchronous client.
            reply = self.redis.eval(script, 1, key, *map(str, args))
            result = await cast(Awaitable[object], reply)
            if not isinstance(result, list) or not all(isinstance(n, int) for n in result):
                raise RedisError("Unexpected control script result")
            return result
        except (RedisError, OSError) as exc:
            self._resume = self.clock() + 5
            structlog.get_logger().warning("redis_unavailable", failure=type(exc).__name__)
            return None

    async def take(self, identity: str) -> Limit:
        capacity = self.config.rate_capacity
        rate = self.config.rate_refill_per_s
        result = await self._eval(_BUCKET, "sentinel:v1:bucket:" + identity, capacity, rate)
        if result is not None:
            return Limit(capacity, result[0], result[1], "redis")
        now = self.clock()
        tokens, at = self._balances.pop(identity, (float(capacity), now))
        tokens = min(float(capacity), tokens + max(0.0, now - at) * rate)
        retry = 0
        if tokens >= 1:
            tokens -= 1
        else:
            retry = math.ceil((1 - tokens) / rate)
        self._balances[identity] = tokens, now
        if len(self._balances) > 10000:
            self._balances.popitem(last=False)
        return Limit(capacity, math.floor(tokens), retry, "memory")

    async def _circuit(self, key: str, op: str, generation: int) -> Permit | None:
        result = await self._eval(
            _CIRCUIT,
            "sentinel:v1:breaker:" + key,
            op,
            generation,
            self.config.breaker_failures,
            self.config.breaker_cooldown_s,
            self.config.probe_lease_s,
        )
        if result is None:
            return None
        return Permit(key, result[0], _STATES[result[1]], result[2], remote=True)

    async def acquire(self, key: str) -> Permit:
        decision = await self._circuit(key, "acquire", 0)
        if decision is not None:
            return decision
        circuit = self._circuits.setdefault(key, _Circuit())
        now = self.clock()
        if circuit.state != "closed":
            if now < circuit.deadline:
                return Permit(
                    key, circuit.generation, circuit.state, math.ceil(circuit.deadline - now)
                )
            circuit.state = "half-open"
            circuit.generation += 1
            circuit.deadline = now + self.config.probe_lease_s
        return Permit(key, circuit.generation, circuit.state)

    async def finish(self, permit: Permit, outcome: Outcome) -> None:
        if permit.retry_after:
            return
        if permit.remote:
            await self._circuit(permit.key, outcome, permit.generation)
            return
        circuit = self._circuits[permit.key]
        if permit.generation != circuit.generation:
            return
        if outcome == "success":
            if circuit.state == "half-open":
                circuit.generation += 1
            circuit.failures = 0
            circuit.state = "closed"
            return
        if outcome == "failure":
            circuit.failures += 1
        if circuit.state == "half-open" or circuit.failures >= self.config.breaker_failures:
            circuit.state = "open"
            circuit.generation += 1
            circuit.deadline = self.clock() + self.config.breaker_cooldown_s


@asynccontextmanager
async def open_traffic(config: Settings) -> AsyncIterator[TrafficControl]:
    client: Redis | None = None
    if config.redis_url and config.redis_url.get_secret_value():
        client = Redis.from_url(
            config.redis_url.get_secret_value(),
            socket_connect_timeout=0.3,
            socket_timeout=0.5,
            retry=Retry(NoBackoff(), 0),
        )
    try:
        yield TrafficControl(config, client)
    finally:
        if client is not None:
            await client.aclose()
