"""Socket lifecycle and isolated gateway process for the load harness."""

import asyncio
import json
import os
import secrets
import socket
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, redirect_stdout
from decimal import Decimal
from pathlib import Path

import psutil
import uvicorn
from fastapi import FastAPI
from pydantic import AnyHttpUrl, SecretStr

from sentinel_llm.domain.finops import Budget, Key, Price, signature

MODEL = "bench"
PRICE = Price(input_usd_per_million=Decimal("1.50"), output_usd_per_million=Decimal("3.75"))
USAGE = {"prompt_tokens": 96, "completion_tokens": 24, "total_tokens": 120}
CHARGE = PRICE.cost(USAGE["prompt_tokens"], USAGE["completion_tokens"])
CAPACITY = 128


@asynccontextmanager
async def serve(app: FastAPI) -> AsyncIterator[tuple[str, uvicorn.Server]]:
    server = uvicorn.Server(
        uvicorn.Config(
            app,
            access_log=False,
            log_config=None,
            timeout_keep_alive=3,
            timeout_graceful_shutdown=5,
        )
    )
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        task = asyncio.create_task(server.serve(sockets=[sock]))
        try:
            async with asyncio.timeout(120):
                while not server.started:
                    if task.done():
                        await task
                        raise RuntimeError("Server did not start")
                    await asyncio.sleep(0.01)
            yield f"http://127.0.0.1:{sock.getsockname()[1]}", server
        finally:
            server.should_exit = True
            await task


async def gateway(database: Path, upstream: str, tokens: list[str]) -> None:
    from sentinel_llm.infrastructure.settings import Settings
    from sentinel_llm.main import create_app

    pepper = SecretStr(secrets.token_hex(32))
    names = [f"team{i}" for i in range(len(tokens))]
    config = Settings(
        _env_file=None,
        upstream_base_url=AnyHttpUrl(upstream + "/v1"),
        database_url=SecretStr("sqlite+aiosqlite:///" + database.as_posix()),
        auth_required=True,
        auth_secret=pepper,
        tenants={name: Budget(budget_usd=Decimal("1000")) for name in names},
        api_keys={
            name: Key(tenant=name, digest=signature(token, pepper), budget_usd=Decimal("1000"))
            for name, token in zip(names, tokens, strict=True)
        },
        prices={MODEL: PRICE},
        cache_enabled=True,
        cache_max_entries=CAPACITY,
        rate_capacity=1000000,
        rate_refill_per_s=1000000,
    )
    app = create_app(config)
    process = psutil.Process()
    # Keep production JSON formatting enabled without mixing request logs with IPC.
    output = sys.stdout
    with (
        await asyncio.to_thread(open, os.devnull, "w", encoding="utf8") as sink,
        redirect_stdout(sink),
    ):
        async with serve(app) as (url, server):
            print(url, file=output, flush=True)
            while command := await asyncio.to_thread(sys.stdin.readline):
                if command.strip() == "flush":
                    await app.state.ledger.writer.flush()
                    print("flushed", file=output, flush=True)
                    continue
                state = server.server_state
                print(
                    json.dumps(
                        {
                            "rss_mib": round(process.memory_info().rss / 2**20, 3),
                            "inbound": len(state.connections),
                            "active": len(state.tasks),
                            "eval_queue": app.state.evaluations.pending.qsize(),
                        }
                    ),
                    file=output,
                    flush=True,
                )


if __name__ == "__main__":
    asyncio.run(gateway(Path(sys.argv[1]), sys.argv[2], json.loads(input())))
