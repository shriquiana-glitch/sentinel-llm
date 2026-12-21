"""Run with python -m benchmarks.run from the repository root."""

import argparse
import asyncio
import json
import math
import os
import platform
import random
import secrets
import sqlite3
import sys
from collections import Counter
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any

import httpx
import uvicorn

from benchmarks.host import CAPACITY, CHARGE, serve
from benchmarks.traffic import Provider, Result, check, cycle, send
from sentinel_llm.domain.finops import usd


@dataclass(frozen=True)
class Plan:
    pairs: int = 300
    users: int = 8
    tenants: int = 4
    seconds: int = 120
    delay_ms: float = 15
    seed: int = 2026


def percentiles(values: list[float]) -> dict[str, float]:
    ordered = sorted(values)
    return {f"p{p}": round(ordered[math.ceil(p * len(ordered) / 100) - 1], 3) for p in (50, 95, 99)}


def summarize(results: list[Result]) -> dict[str, Any]:
    report = {}
    for kind in sorted({r.scenario for r in results}):
        batch = [r for r in results if r.scenario == kind]
        first = [r.ttft_ms for r in batch if r.ttft_ms is not None]
        report[kind] = {"n": len(batch), "ms": percentiles([r.ms for r in batch])}
        if first:
            report[kind]["ttft_ms"] = percentiles(first)
    return report


def ledger(database: Path) -> dict[str, tuple[int, int, int]]:
    conn = sqlite3.connect(database)
    try:
        return {
            str(tenant): (int(n), int(cost), int(pending))
            for tenant, n, cost, pending in conn.execute(
                "SELECT tenant,count(*),sum(cost),sum(CASE WHEN source='pending' "
                "THEN 1 ELSE 0 END) FROM sentinel_usage GROUP BY tenant"
            )
        }
    finally:
        conn.close()


@asynccontextmanager
async def launch(
    upstream: str, database: Path, tokens: list[str]
) -> AsyncIterator[tuple[str, asyncio.subprocess.Process]]:
    env = {k: v for k, v in os.environ.items() if not k.startswith(("SENTINEL_", "OTEL_"))}
    proc = await asyncio.create_subprocess_exec(
        sys.executable,
        "-m",
        "benchmarks.host",
        str(database),
        upstream,
        env=env,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
    )
    assert proc.stdout and proc.stdin
    try:
        proc.stdin.write(json.dumps(tokens).encode() + b"\n")
        url = (await asyncio.wait_for(proc.stdout.readline(), 150)).decode().strip()
        check(url.startswith("http://127.0.0.1:"), "Gateway startup failed")
        yield url, proc
    finally:
        proc.stdin.close()
        try:
            await asyncio.wait_for(proc.wait(), 20)
        except TimeoutError:
            proc.kill()
            await proc.wait()
            raise
    check(proc.returncode == 0, "Unclean gateway shutdown")


async def flush_receipts(proc: asyncio.subprocess.Process) -> None:
    assert proc.stdout and proc.stdin
    proc.stdin.write(b"flush\n")
    result = await asyncio.wait_for(proc.stdout.readline(), 15)
    check(result.strip() == b"flushed", "Receipt flush failed")


async def snapshot(proc: asyncio.subprocess.Process, server: uvicorn.Server) -> dict[str, float]:
    assert proc.stdout and proc.stdin
    proc.stdin.write(b"sample\n")
    sample: dict[str, float] = json.loads(await asyncio.wait_for(proc.stdout.readline(), 10))
    sample["upstream"] = len(server.server_state.connections)
    return sample


async def compare(
    client: httpx.AsyncClient, upstream: str, gateway: str, tokens: list[str], plan: Plan
) -> dict[str, Any]:
    rng = random.Random(plan.seed)
    for tenant in range(plan.tenants):
        await send(client, gateway, tokens, tenant, "miss", "baseline")
        await send(client, gateway, tokens, tenant, "hit", "baseline")
    records: list[Result] = []
    differences = []
    for i in range(plan.pairs + 10):
        times = {}
        for kind in rng.sample(["direct", "bypass", "hit"], 3):
            result = await send(
                client,
                upstream if kind == "direct" else gateway,
                tokens,
                i % plan.tenants,
                kind,
                "baseline",
            )
            times[kind] = result.ms
            if i >= 10:
                records.append(result)
        if i >= 10:
            differences.append(times["bypass"] - times["direct"])
        exact = await send(client, gateway, tokens, i % plan.tenants, "exact_hit", "baseline")
        if i >= 10:
            records.append(exact)
    # Each first paraphrase uses a new scope, forcing a real cold embedding.
    for i in range(min(plan.pairs, 50)):
        context = f"cold{i}"
        await send(client, gateway, tokens, i % plan.tenants, "miss", context)
        records.append(await send(client, gateway, tokens, i % plan.tenants, "cold_hit", context))
    return {**summarize(records), "paired_overhead_ms": percentiles(differences)}


async def load(
    client: httpx.AsyncClient,
    url: str,
    tokens: list[str],
    plan: Plan,
    seconds: int,
    label: str,
    proc: asyncio.subprocess.Process,
    server: uvicorn.Server,
) -> tuple[list[Result], float, list[dict[str, float]]]:
    records: list[Result] = []
    samples: list[dict[str, float]] = []
    start = perf_counter()
    end = start + seconds

    async def user(index: int) -> None:
        rng = random.Random(plan.seed + index)
        tenant = index % plan.tenants
        batch = 0
        while perf_counter() < end:
            batch += 1
            for step, kind in enumerate(cycle(rng)):
                slot = step if kind.endswith("miss") else 0
                context = f"{label}u{index}b{batch}s{slot}"
                records.append(await send(client, url, tokens, tenant, kind, context))

    async def monitor() -> None:
        for step in range(1, 13):
            await asyncio.sleep(max(0, start + seconds * step / 12 - perf_counter()))
            status = await snapshot(proc, server)
            status.update(seconds=round(perf_counter() - start, 2), completed=len(records))
            samples.append(status)
            if label == "load":
                print(status, flush=True)

    async with asyncio.TaskGroup() as group:
        group.create_task(monitor())
        for index in range(plan.users):
            group.create_task(user(index))
    return records, perf_counter() - start, samples


def reconcile(
    before: dict[str, tuple[int, int, int]],
    after: dict[str, tuple[int, int, int]],
    calls: int,
    results: list[Result],
    tenants: int,
) -> dict[str, Any]:
    counts = Counter(r.scenario for r in results)
    hits = counts["hit"] + counts["sse_hit"]
    misses = counts["miss"] + counts["sse_miss"]
    check(calls == misses + counts["bypass"], "Unexpected provider calls")
    total = 0
    for i in range(tenants):
        scope = f"team{i}"
        entries = [r for r in results if r.tenant == i and r.scenario != "attack"]
        billed = sum(not r.scenario.endswith("hit") for r in entries)
        n, cost, pending = after[scope]
        n0, cost0, pending0 = before[scope]
        check(
            pending == pending0 == 0 and n - n0 == len(entries) and cost - cost0 == CHARGE * billed,
            f"Ledger mismatch for {scope}",
        )
        total += cost - cost0
    return {
        "counts": dict(counts),
        "per_tenant": dict(Counter(r.tenant for r in results)),
        "provider_calls": calls,
        "hit_rate": hits / (hits + misses),
        "usd": usd(total),
        "no_cache_usd": usd((hits + calls) * CHARGE),
        "saved_usd": usd(hits * CHARGE),
        "saved_fraction": hits / (hits + calls),
    }


async def run(plan: Plan, database: Path) -> dict[str, Any]:
    provider = Provider(plan.delay_ms)
    tokens = [secrets.token_urlsafe(32) for _ in range(plan.tenants)]
    async with (
        serve(provider.app) as (upstream, server),
        launch(upstream, database, tokens) as (url, proc),
    ):
        async with httpx.AsyncClient(
            trust_env=False, timeout=30, limits=httpx.Limits(max_connections=plan.users)
        ) as client:
            comparison = await compare(client, upstream, url, tokens, plan)
            print("Paired trials", comparison, flush=True)
            warmup = min(15, max(1, plan.seconds // 6))
            await load(client, url, tokens, plan, warmup, "warm", proc, server)
            await flush_receipts(proc)
            baseline = await snapshot(proc, server)
            before = await asyncio.to_thread(ledger, database)
            initial = provider.calls
            results, elapsed, samples = await load(
                client, url, tokens, plan, plan.seconds, "load", proc, server
            )
            await flush_receipts(proc)
            after = await asyncio.to_thread(ledger, database)
            totals = reconcile(before, after, provider.calls - initial, results, plan.tenants)
        await asyncio.sleep(5)
        idle = await snapshot(proc, server)
        check(
            not any(idle[name] for name in ("active", "inbound", "upstream", "eval_queue")),
            f"Outstanding resources after cooldown: {idle}",
        )
        growth = idle["rss_mib"] - baseline["rss_mib"]
        check(growth <= 32, f"RSS growth exceeded 32 MiB: {growth:.2f}")
        return {
            "finished_utc": datetime.now(UTC).isoformat(),
            "plan": asdict(plan),
            "python": platform.python_version(),
            "platform": platform.platform(),
            "logical_cpus": os.cpu_count(),
            "cache_capacity": CAPACITY,
            "comparison": comparison,
            "warmup_seconds": warmup,
            "mixed": {
                "n": len(results),
                "seconds": round(elapsed, 3),
                "rps": round(len(results) / elapsed, 3),
                "ms": percentiles([r.ms for r in results]),
                "scenarios": summarize(results),
                **totals,
            },
            "resources": {
                "baseline": baseline,
                "samples": samples,
                "idle": idle,
                "residual_mib": round(growth, 3),
            },
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=int, default=Plan.pairs)
    parser.add_argument("--users", type=int, default=Plan.users)
    parser.add_argument("--tenants", type=int, default=Plan.tenants)
    parser.add_argument("--seconds", type=int, default=Plan.seconds)
    parser.add_argument("--delay-ms", type=float, default=Plan.delay_ms)
    parser.add_argument("--seed", type=int, default=Plan.seed)
    parser.add_argument("--out", type=Path, default=Path("benchmark.json"))
    args = parser.parse_args()
    if not (
        1 <= args.tenants <= args.users <= 16
        and args.seconds >= 1
        and args.pairs >= 1
        and 0 <= args.delay_ms <= 1000
    ):
        parser.error("Use 1..16 users, tenants <= users, positive duration/pairs and 0..1000 ms.")
    out = args.out
    del args.out
    with TemporaryDirectory() as folder:
        report = asyncio.run(run(Plan(**vars(args)), Path(folder) / "bench.db"))
    print("Mixed traffic", report["mixed"])
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
