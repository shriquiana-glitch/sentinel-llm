"""Transactional budget holds, idempotent settlement and versioned Redis snapshots."""

import asyncio
import sqlite3
from collections.abc import AsyncIterator, Awaitable, Iterator
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass
from threading import Lock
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
from sentinel_llm.domain.finops import Budget, Principal, Usage, usd
from sentinel_llm.infrastructure.notifier import Notifier
from sentinel_llm.infrastructure.receipts import Receipt, ReceiptWriter
from sentinel_llm.infrastructure.settings import Settings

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


def summarize(
    user: Principal,
    accounts: list[Balance],
    charge: int = 0,
    notifier: Notifier | None = None,
    request_id: str = "",
) -> Snapshot:
    available: list[int] = []
    warning = False
    for (_, policy), account in zip(user.accounts, accounts, strict=True):
        if policy.limit is None:
            continue
        available.append(max(0, policy.limit - account.held - account.spent))
        threshold = policy.limit * policy.soft_limit
        warning |= account.spent >= threshold
        if account.spent - charge < threshold <= account.spent:
            if notifier:
                notifier.submit(
                    "budget_soft_limit",
                    request_id=request_id,
                    tenant=user.tenant,
                    account=account.account,
                    spent_usd=usd(account.spent),
                    limit_usd=usd(policy.limit),
                    soft_limit=str(policy.soft_limit),
                )
            structlog.get_logger().warning(
                "budget_soft_limit",
                account=account.account,
                spent_usd=usd(account.spent),
                limit_usd=usd(policy.limit),
            )
    return Snapshot(min(available, default=None), warning, tuple(accounts))


_READ = (
    "SELECT account, spent, held, revision FROM sentinel_accounts WHERE account IN (:tenant, :key)"
)
_INSERT_FREE = """INSERT INTO sentinel_usage
    (request_id,tenant,key_id,provider,model,created,reserved,cost,
     prompt_tokens,completion_tokens,source)
    VALUES(:rid,:tenant,:key,:provider,:model,:created,0,:cost,:prompt,:completion,:source)
    ON CONFLICT(request_id) DO NOTHING"""


class _FileLedger:
    """One thread hop per monetary transaction. Keep the SQLite writer lock short."""

    def __init__(self, path: str) -> None:
        self.connection = sqlite3.connect(path, check_same_thread=False)
        self.connection.execute("PRAGMA synchronous=FULL")
        self.lock = Lock()

    def close(self) -> None:
        with self.lock:
            self.connection.close()

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        # Cancellation of a to_thread waiter does not stop the worker thread.
        try:
            with self.lock, self.connection as db:
                db.execute("BEGIN IMMEDIATE")
                yield db
        except sqlite3.Error as exc:
            raise GatewayError(503, "ledger_unavailable", "Accounting is unavailable.") from exc

    def read(self, user: Principal) -> Snapshot:
        try:
            with self.lock:
                return self._snapshot(user)
        except sqlite3.Error as exc:
            raise GatewayError(503, "ledger_unavailable", "Accounting is unavailable.") from exc

    def _snapshot(self, user: Principal) -> Snapshot:
        names = [name for name, _ in user.accounts]
        rows = self.connection.execute(_READ, {"tenant": names[0], "key": names[1]})
        values = {row[0]: Balance(*row) for row in rows}
        return summarize(user, [values.get(n, Balance(n, 0, 0, 0)) for n in names])

    def reserve(
        self, user: Principal, request_id: str, provider: str, model: str, amount: int
    ) -> tuple[bool, Snapshot]:
        with self.transaction() as db:
            before = self._snapshot(user)
            if before.remaining is not None and (
                before.remaining == 0 or amount > before.remaining
            ):
                return False, before
            db.executemany(
                """INSERT INTO sentinel_accounts(account,held,revision) VALUES(?,?,1)
                   ON CONFLICT(account) DO UPDATE SET held=held+excluded.held,
                   revision=revision+1""",
                [(b.account, amount) for b in before.accounts],
            )
            db.execute(
                """INSERT INTO sentinel_usage
                (request_id,tenant,key_id,provider,model,created,reserved,source)
                VALUES(?,?,?,?,?,?,?,'pending')""",
                (request_id, user.tenant, user.key_id, provider, model, int(time()), amount),
            )
            return True, self._snapshot(user)

    def finish(
        self, user: Principal, request_id: str, usage: Usage | None, cost: int | None
    ) -> tuple[Snapshot, bool]:
        with self.transaction() as db:
            where = " WHERE request_id=? AND tenant=? AND key_id=? AND source='pending'"
            args = (request_id, user.tenant, user.key_id)
            row = db.execute("SELECT reserved FROM sentinel_usage" + where, args).fetchone()
            if row is None:
                return self._snapshot(user), False
            if usage is None:
                db.execute("DELETE FROM sentinel_usage" + where, args)
            else:
                db.execute(
                    """UPDATE sentinel_usage SET cost=?,prompt_tokens=?,
                           completion_tokens=?,source=?"""
                    + where,
                    (cost, usage.prompt, usage.completion, usage.source, *args),
                )
            db.executemany(
                """UPDATE sentinel_accounts SET spent=spent+?,held=held-?,revision=revision+1
                   WHERE account=?""",
                [(cost or 0, row[0], name) for name, _ in user.accounts],
            )
            return self._snapshot(user), True


class Ledger:
    def __init__(
        self,
        engine: AsyncEngine,
        redis: Redis | None,
        config: Settings | None = None,
        notifier: Notifier | None = None,
    ) -> None:
        self.notifier = notifier
        self.active: set[str] = set()
        self.writer = ReceiptWriter(
            self._write_free,
            config.receipt_batch_size if config else 64,
            config.receipt_flush_s if config else 0.1,
            config.receipt_queue_size if config else 4096,
        )
        self.engine = engine
        self.redis = redis
        self._sqlite = engine.dialect.name == "sqlite"
        self._lock = asyncio.Lock()
        self.file_ledger: _FileLedger | None = None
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
            if self._sqlite:
                # Keep SQLite's durable synchronization, avoid journal churn per receipt.
                await conn.exec_driver_sql("PRAGMA journal_mode=WAL")
            await conn.execute(text(_ACCOUNTS))
            await conn.execute(text(_RECEIPTS))
            await conn.execute(text(_EVALUATIONS))
            await conn.execute(
                text(
                    "CREATE TABLE IF NOT EXISTS sentinel_leases "
                    "(rid TEXT PRIMARY KEY, touched BIGINT NOT NULL)"
                )
            )
            await conn.execute(
                text(
                    "CREATE INDEX IF NOT EXISTS sentinel_pending_age "
                    "ON sentinel_usage(created) WHERE source='pending'"
                )
            )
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

    async def preflight(self, user: Principal) -> Snapshot:
        # A positive local hint saves a read on SQLite. Never use it to authorize
        # delivery or inference. Both paths check funds inside a SQL transaction.
        if self.file_ledger:
            names = [name for name, _ in user.accounts]
            if all(name in self.counters for name in names):
                current = summarize(user, [self.counters[name] for name in names])
                if current.remaining:
                    return current
        return await self.snapshot(user)

    async def snapshot(self, user: Principal) -> Snapshot:
        if self.file_ledger:
            return await asyncio.to_thread(self.file_ledger.read, user)
        async with self._transaction() as conn:
            return await self._balances(conn, user)

    async def _balances(self, conn: AsyncConnection, user: Principal) -> Snapshot:
        tenant, key = (name for name, _ in user.accounts)
        result = await conn.execute(
            text(_READ),
            {"tenant": tenant, "key": key},
        )
        current = {
            row.account: Balance(row.account, row.spent, row.held, row.revision) for row in result
        }
        return summarize(
            user, [current.get(name, Balance(name, 0, 0, 0)) for name in (tenant, key)]
        )

    async def _write_free(self, rows: list[Receipt]) -> None:
        async with self._transaction() as conn:
            await conn.execute(text(_INSERT_FREE), rows)

    def record_free(
        self,
        user: Principal,
        request_id: str,
        provider: str,
        model: str,
        usage: Usage,
        cost: int | None,
    ) -> None:
        if cost not in (None, 0):
            raise ValueError("Monetary charges require immediate settlement")
        self.writer.enqueue(
            {
                "rid": request_id,
                "tenant": user.tenant,
                "key": user.key_id,
                "provider": provider,
                "model": model,
                "created": int(time()),
                "cost": cost,
                "prompt": usage.prompt,
                "completion": usage.completion,
                "source": usage.source,
            }
        )

    async def cached(self, user: Principal, request_id: str, provider: str, model: str) -> Snapshot:
        # Admission still reads authoritative SQL. Only the receipt is deferred.
        current = await self.snapshot(user)
        if current.remaining != 0:
            self.record_free(user, request_id, provider, model, Usage(0, 0, "cache"), 0)
        return current

    async def sweep(self, ttl: int) -> int:
        """Recheck pending state under the same account locks used by finish()."""
        cutoff = int(time()) - ttl
        count = 0
        while True:
            released: list[tuple[str, str, int, Snapshot]] = []
            async with self._transaction() as conn:
                if self._sqlite:
                    await conn.exec_driver_sql("BEGIN IMMEDIATE")
                await conn.execute(
                    text("DELETE FROM sentinel_leases WHERE touched < :cutoff"), {"cutoff": cutoff}
                )
                rows = (
                    await conn.execute(
                        text("""
                    SELECT request_id,tenant,key_id,reserved FROM sentinel_usage u
                    WHERE source='pending' AND cost IS NULL AND created < :cutoff
                    AND NOT EXISTS (SELECT 1 FROM sentinel_leases l WHERE l.rid=u.request_id)
                    ORDER BY tenant,key_id,request_id LIMIT 100
                """),
                        {"cutoff": cutoff},
                    )
                ).all()
                for row in rows:
                    principal = Principal(row.tenant, row.key_id, Budget(), Budget())
                    balances = await self._accounts(conn, principal)
                    changed = await conn.execute(
                        text("""
                        UPDATE sentinel_usage SET source='expired',cost=0
                        WHERE request_id=:rid AND source='pending' AND cost IS NULL
                          AND tenant=:tenant AND key_id=:key AND created < :cutoff
                          AND NOT EXISTS (SELECT 1 FROM sentinel_leases WHERE rid=:rid)
                    """),
                        {
                            "rid": row.request_id,
                            "tenant": row.tenant,
                            "key": row.key_id,
                            "cutoff": cutoff,
                        },
                    )
                    if changed.rowcount == 1:
                        await self._change(conn, balances, -row.reserved, 0)
                        released.append(
                            (
                                row.request_id,
                                row.tenant,
                                row.reserved,
                                summarize(principal, balances),
                            )
                        )
            for rid, tenant, held, snapshot in released:
                structlog.get_logger().info(
                    "budget_hold_expired", request_id=rid, tenant=tenant, released_usd=usd(held)
                )
                await self._publish(snapshot)
            count += len(released)
            if len(rows) < 100:
                return count

    async def maintain(self, ttl: int, interval: float, stop: asyncio.Event) -> None:
        # A lease protects long SSE calls across gateway replicas without changing created.
        next_sweep = monotonic() + interval
        while not stop.is_set():
            try:
                async with asyncio.timeout(min(interval, ttl / 3)):
                    await stop.wait()
                return
            except TimeoutError:
                pass
            try:
                if self.active:
                    active = tuple(self.active)
                    now = int(time())
                    async with self._transaction() as conn:
                        await conn.execute(
                            text("""
                            INSERT INTO sentinel_leases(rid,touched) VALUES(:rid,:now)
                            ON CONFLICT(rid) DO UPDATE SET touched=excluded.touched
                        """),
                            [{"rid": rid, "now": now} for rid in active],
                        )
                if monotonic() >= next_sweep:
                    await self.sweep(ttl)
                    next_sweep = monotonic() + interval
            except GatewayError as exc:
                structlog.get_logger().warning("budget_sweep_failed", failure=exc.code)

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
        if self.file_ledger:
            ok, current = await asyncio.to_thread(
                self.file_ledger.reserve, user, request_id, provider, model, amount
            )
            await self._publish(current)
            return ok, current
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
        if self.file_ledger:
            result, changed = await asyncio.to_thread(
                self.file_ledger.finish, user, request_id, usage, cost
            )
            if not changed:
                return result
            snapshot = summarize(user, list(result.accounts), cost or 0, self.notifier, request_id)
            await self._publish(snapshot)
            return snapshot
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
        snapshot = summarize(user, balances, cost or 0, self.notifier, request_id)
        await self._publish(snapshot)
        return snapshot

    async def receipt(self, user: Principal, request_id: str) -> dict[str, object] | None:
        if any(row["rid"] == request_id for row in self.writer.pending):
            await self.writer.flush()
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
async def open_ledger(
    url: str,
    redis: Redis | None,
    *,
    config: Settings | None = None,
    notifier: Notifier | None = None,
) -> AsyncIterator[Ledger]:
    engine = create_async_engine(
        url, hide_parameters=True, pool_pre_ping=url.startswith("postgresql")
    )
    ledger = Ledger(engine, redis, config, notifier)
    try:
        await ledger.initialize()
        filename = engine.url.database
        if (
            engine.dialect.name == "sqlite"
            and filename
            and filename != ":memory:"
            and not engine.url.query
        ):
            ledger.file_ledger = await asyncio.to_thread(_FileLedger, filename)
        stop = asyncio.Event()
        if config:
            await ledger.sweep(config.hold_ttl_s)
        async with asyncio.TaskGroup() as workers:
            writer = workers.create_task(ledger.writer.run(), name="sentinel-receipts")
            if config:
                workers.create_task(
                    ledger.maintain(config.hold_ttl_s, config.sweep_interval_s, stop),
                    name="sentinel-budget-sweeper",
                )
            try:
                yield ledger
            finally:
                stop.set()
                ledger.writer.stopping = True
                ledger.writer.signal.set()
                # Drain before TaskGroup cancels children on an exceptional lifespan exit.
                await writer
    finally:
        if ledger.file_ledger:
            await asyncio.to_thread(ledger.file_ledger.close)
        await engine.dispose()
