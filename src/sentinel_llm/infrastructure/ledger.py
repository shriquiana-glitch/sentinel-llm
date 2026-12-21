"""Transactional budget holds, idempotent settlement and versioned Redis snapshots."""

import asyncio
from collections.abc import AsyncIterator, Awaitable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from time import monotonic, time, time_ns
from typing import cast

import structlog
from redis.asyncio import Redis
from redis.exceptions import RedisError
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine, create_async_engine

from sentinel_llm.application.chat import GatewayError
from sentinel_llm.domain.evaluation import Sample, Scores
from sentinel_llm.domain.finops import Principal, Usage, usd

_EVALUATIONS = """CREATE TABLE IF NOT EXISTS sentinel_evaluations (
    request_id TEXT PRIMARY KEY, tenant TEXT NOT NULL, cohort TEXT NOT NULL,
    trace_id TEXT NOT NULL, judge TEXT NOT NULL, created_ns BIGINT NOT NULL,
    relevance DOUBLE PRECISION NOT NULL, faithfulness DOUBLE PRECISION NOT NULL,
    hallucination DOUBLE PRECISION NOT NULL, toxicity DOUBLE PRECISION NOT NULL,
    quality DOUBLE PRECISION NOT NULL, drift DOUBLE PRECISION,
    alerted INTEGER NOT NULL DEFAULT 0)"""

_ACCOUNTS = """CREATE TABLE IF NOT EXISTS sentinel_accounts (
    account TEXT PRIMARY KEY, spent BIGINT NOT NULL DEFAULT 0,
    held BIGINT NOT NULL DEFAULT 0 CHECK (held >= 0), revision BIGINT NOT NULL DEFAULT 0)"""
_RECEIPTS = """CREATE TABLE IF NOT EXISTS sentinel_usage (
    request_id TEXT PRIMARY KEY, tenant TEXT NOT NULL, key_id TEXT NOT NULL,
    provider TEXT NOT NULL, model TEXT NOT NULL, created BIGINT NOT NULL,
    reserved BIGINT NOT NULL, cost BIGINT, prompt_tokens BIGINT, completion_tokens BIGINT,
    source TEXT NOT NULL)"""
# Publish both counters in one operation. Late writers cannot roll back newer SQL snapshots.
# Monetary values stay decimal strings throughout Lua to avoid double precision loss.
_PUBLISH = """
for i,key in ipairs(KEYS) do
    local j = (i-1)*3
    local version = tonumber(redis.call('HGET',key,'revision') or '-1')
    if version < tonumber(ARGV[j+1]) then
        redis.call('HSET',key,'revision',ARGV[j+1],'spent',ARGV[j+2],'held',ARGV[j+3])
    end
end
return 1
"""


@dataclass(frozen=True, slots=True)
class Balance:
    account: str
    spent: int
    held: int
    revision: int


@dataclass(frozen=True, slots=True)
class Snapshot:
    remaining: int | None
    warning: bool
    accounts: tuple[Balance, ...]


def summarize(user: Principal, accounts: list[Balance], charge: int = 0) -> Snapshot:
    available: list[int] = []
    warning = False
    for (_, policy), account in zip(user.accounts, accounts, strict=True):
        if policy.limit is None:
            continue
        available.append(max(0, policy.limit - account.held - account.spent))
        threshold = policy.limit * policy.soft_limit
        warning |= account.spent >= threshold
        if account.spent - charge < threshold <= account.spent:
            structlog.get_logger().warning(
                "budget_soft_limit",
                account=account.account,
                spent_usd=usd(account.spent),
                limit_usd=usd(policy.limit),
            )
    return Snapshot(min(available, default=None), warning, tuple(accounts))


class Ledger:
    def __init__(self, engine: AsyncEngine, redis: Redis | None) -> None:
        self.engine = engine
        self.redis = redis
        self._sqlite = engine.dialect.name == "sqlite"
        self._lock = asyncio.Lock()
        self._retry_at = 0.0
        self.counters: dict[str, Balance] = {}

    @asynccontextmanager
    async def _transaction(self) -> AsyncIterator[AsyncConnection]:
        # In-memory SQLite uses one physical connection. PostgreSQL locks only the two accounts.
        if self._sqlite:
            await self._lock.acquire()
        try:
            async with self.engine.begin() as conn:
                yield conn
        except SQLAlchemyError as exc:
            raise GatewayError(503, "ledger_unavailable", "Accounting is unavailable.") from exc
        finally:
            if self._sqlite:
                self._lock.release()

    async def initialize(self) -> None:
        async with self._transaction() as conn:
            await conn.execute(text(_ACCOUNTS))
            await conn.execute(text(_RECEIPTS))
            await conn.execute(text(_EVALUATIONS))
            await conn.execute(
                text(
                    "CREATE INDEX IF NOT EXISTS sentinel_eval_window ON "
                    "sentinel_evaluations(tenant, cohort, judge, created_ns DESC)"
                )
            )

    async def audit(
        self, sample: Sample, scores: Scores, judge: str, window: int, threshold: float
    ) -> float | None:
        """Compare adjacent windows for the same tenant, serving model and judge."""
        scope = {"tenant": sample.tenant, "cohort": sample.cohort, "judge": judge}
        async with self._transaction() as conn:
            inserted = await conn.execute(
                text("""
                INSERT INTO sentinel_evaluations
                (request_id,tenant,cohort,trace_id,judge,created_ns,relevance,faithfulness,
                 hallucination,toxicity,quality) VALUES
                (:rid,:tenant,:cohort,:trace,:judge,:created,:relevance,:faithfulness,
                 :hallucination,:toxicity,:quality) ON CONFLICT(request_id) DO NOTHING
            """),
                {
                    **scope,
                    **scores.model_dump(),
                    "rid": sample.request_id,
                    "trace": sample.traceparent.split("-")[1],
                    "created": time_ns(),
                    "quality": scores.quality,
                },
            )
            if not inserted.rowcount:
                return None
            rows = await conn.execute(
                text("""
                SELECT quality FROM sentinel_evaluations
                WHERE tenant=:tenant AND cohort=:cohort AND judge=:judge
                ORDER BY created_ns DESC, request_id DESC LIMIT :count
            """),
                {**scope, "count": 2 * window},
            )
            values = [float(value) for value in rows.scalars()]
            if len(values) < 2 * window:
                return None
            drop = (sum(values[window:]) - sum(values[:window])) / window
            await conn.execute(
                text("""
                UPDATE sentinel_evaluations SET drift=:drop, alerted=:alert WHERE request_id=:rid
            """),
                {"drop": drop, "alert": int(drop >= threshold), "rid": sample.request_id},
            )
            return drop if drop >= threshold else None

    async def snapshot(self, user: Principal) -> Snapshot:
        tenant, key = (name for name, _ in user.accounts)
        async with self._transaction() as conn:
            result = await conn.execute(
                text(
                    "SELECT account, spent, held, revision FROM sentinel_accounts "
                    "WHERE account IN (:tenant, :key)"
                ),
                {"tenant": tenant, "key": key},
            )
            current = {
                row.account: Balance(row.account, row.spent, row.held, row.revision)
                for row in result
            }
        return summarize(
            user, [current.get(name, Balance(name, 0, 0, 0)) for name in (tenant, key)]
        )

    async def _publish(self, snapshot: Snapshot) -> None:
        keys: list[str] = []
        values: list[str] = []
        for item in snapshot.accounts:
            previous = self.counters.get(item.account)
            if previous is None or item.revision > previous.revision:
                self.counters[item.account] = item
            keys.append("sentinel:{finops}:v1:" + item.account)
            values.extend((str(item.revision), str(item.spent), str(item.held)))
        if self.redis is not None and monotonic() >= self._retry_at:
            try:
                result = self.redis.eval(_PUBLISH, len(keys), *keys, *values)
                await cast(Awaitable[object], result)
            except (RedisError, OSError) as exc:
                self._retry_at = monotonic() + 5
                structlog.get_logger().warning(
                    "spend_mirror_unavailable", failure=type(exc).__name__
                )

    async def _accounts(self, conn: AsyncConnection, user: Principal) -> list[Balance]:
        balances: list[Balance] = []
        for name, _ in user.accounts:
            params = {"name": name}
            await conn.execute(
                text(
                    "INSERT INTO sentinel_accounts(account) VALUES (:name) "
                    "ON CONFLICT(account) DO NOTHING"
                ),
                params,
            )
            lock = "" if self._sqlite else " FOR UPDATE"
            row = (
                await conn.execute(
                    text(
                        "SELECT spent, held, revision FROM sentinel_accounts "
                        "WHERE account=:name" + lock
                    ),
                    params,
                )
            ).one()
            balances.append(Balance(name, row.spent, row.held, row.revision))
        return balances

    async def _change(
        self, conn: AsyncConnection, balances: list[Balance], held: int, spent: int
    ) -> None:
        for i, item in enumerate(balances):
            await conn.execute(
                text(
                    "UPDATE sentinel_accounts SET spent=spent+:spent, "
                    "held=held+:held, revision=revision+1 WHERE account=:name"
                ),
                {"spent": spent, "held": held, "name": item.account},
            )
            balances[i] = Balance(
                item.account, item.spent + spent, item.held + held, item.revision + 1
            )

    async def reserve(
        self, user: Principal, request_id: str, provider: str, model: str, amount: int
    ) -> tuple[bool, Snapshot]:
        async with self._transaction() as conn:
            balances = await self._accounts(conn, user)
            before = summarize(user, balances)
            if before.remaining is not None and (
                before.remaining == 0 or amount > before.remaining
            ):
                return False, before
            await self._change(conn, balances, amount, 0)
            await conn.execute(
                text("""INSERT INTO sentinel_usage
                (request_id,tenant,key_id,provider,model,created,reserved,source)
                VALUES(:rid,:tenant,:key,:provider,:model,:created,:amount,'pending')"""),
                {
                    "rid": request_id,
                    "tenant": user.tenant,
                    "key": user.key_id,
                    "provider": provider,
                    "model": model,
                    "created": int(time()),
                    "amount": amount,
                },
            )
        snapshot = summarize(user, balances)
        await self._publish(snapshot)
        return True, snapshot

    async def finish(
        self, user: Principal, request_id: str, usage: Usage | None, cost: int | None
    ) -> Snapshot:
        async with self._transaction() as conn:
            balances = await self._accounts(conn, user)
            params = {"rid": request_id, "tenant": user.tenant, "key": user.key_id}
            where = " WHERE request_id=:rid AND tenant=:tenant AND key_id=:key AND source='pending'"
            held = (
                await conn.execute(text("SELECT reserved FROM sentinel_usage" + where), params)
            ).scalar_one_or_none()
            if held is None:
                return summarize(user, balances)
            if usage is None:
                await conn.execute(text("DELETE FROM sentinel_usage" + where), params)
            else:
                await conn.execute(
                    text(
                        "UPDATE sentinel_usage SET cost=:cost, prompt_tokens=:prompt,"
                        "completion_tokens=:completion, source=:source" + where
                    ),
                    {
                        **params,
                        "cost": cost,
                        "prompt": usage.prompt,
                        "completion": usage.completion,
                        "source": usage.source,
                    },
                )
            await self._change(conn, balances, -held, cost or 0)
        snapshot = summarize(user, balances, cost or 0)
        await self._publish(snapshot)
        return snapshot

    async def receipt(self, user: Principal, request_id: str) -> dict[str, object] | None:
        async with self._transaction() as conn:
            result = await conn.execute(
                text("""SELECT request_id,provider,model,source,
                prompt_tokens,completion_tokens,cost,reserved,created FROM sentinel_usage
                WHERE request_id=:rid AND tenant=:tenant AND key_id=:key"""),
                {"rid": request_id, "tenant": user.tenant, "key": user.key_id},
            )
            row = result.mappings().one_or_none()
        if row is None:
            return None
        data = dict(row)
        cost = data.pop("cost")
        data["cost_usd"] = None if cost is None else usd(cost)
        data["reserved_usd"] = usd(data.pop("reserved"))
        return data


@asynccontextmanager
async def open_ledger(url: str, redis: Redis | None) -> AsyncIterator[Ledger]:
    engine = create_async_engine(url, hide_parameters=True, pool_pre_ping=True)
    try:
        ledger = Ledger(engine, redis)
        await ledger.initialize()
        yield ledger
    finally:
        await engine.dispose()
