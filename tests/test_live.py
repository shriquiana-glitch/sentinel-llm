"""Exercise both HTTP hops over loopback; no model or external network required."""

import asyncio
import socket
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import httpx
import uvicorn
from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import AnyHttpUrl

from sentinel_llm.infrastructure.settings import Settings
from sentinel_llm.main import create_app


@asynccontextmanager
async def serve(app: FastAPI) -> AsyncIterator[str]:
    config = uvicorn.Config(app, log_config=None, access_log=False, timeout_graceful_shutdown=2)
    server = uvicorn.Server(config)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        task = asyncio.create_task(server.serve(sockets=[sock]))
        try:
            # Cold imports and certificate loading on slow filesystems can take
            # longer than a chat read. Keep the client read deadline independent.
            async with asyncio.timeout(60):
                while not server.started:
                    if task.done():
                        await task
                        raise RuntimeError("Server exited during startup")
                    await asyncio.sleep(0.01)
            yield f"http://127.0.0.1:{sock.getsockname()[1]}"
        finally:
            server.should_exit = True
            await task


async def test_live_json_and_incremental_sse() -> None:
    backend = FastAPI()
    first_received = asyncio.Event()
    event = 'data: {"choices":[{"delta":{"content":"Hello"}}]}'

    async def events() -> AsyncIterator[str]:
        yield event + "\n\n"
        # A buffering proxy deadlocks here and fails the client's read timeout.
        await first_received.wait()
        yield "data: [DONE]\n\n"

    @backend.post("/v1/chat/completions")
    async def complete(request: Request) -> Response:
        assert "authorization" not in request.headers
        assert "cookie" not in request.headers
        if (await request.json()).get("stream"):
            return StreamingResponse(events(), media_type="text/event-stream")
        reply = JSONResponse({"choices": [{"message": {"role": "assistant", "content": "Hello"}}]})
        reply.set_cookie("session", "provider-session")
        return reply

    path = "/v1/chat/completions"
    body = {"model": "test", "messages": [{"role": "user", "content": "Say hello"}]}
    async with serve(backend) as upstream:
        settings = Settings(upstream_base_url=AnyHttpUrl(f"{upstream}/v1"))
        async with (
            serve(create_app(settings)) as url,
            httpx.AsyncClient(base_url=url, timeout=5, trust_env=False) as client,
        ):
            assert (await client.get("/healthz")).json() == {"status": "ok"}
            reply = await client.post(path, json=body)
            assert reply.json()["choices"][0]["message"]["content"] == "Hello"
            async with client.stream("POST", path, json={**body, "stream": True}) as response:
                lines = response.aiter_lines()
                assert await anext(lines) == event
                assert await anext(lines) == ""
                first_received.set()
                assert [line async for line in lines] == ["data: [DONE]", ""]


async def test_disconnect_releases_provider_connection() -> None:
    backend = FastAPI()
    disconnected = asyncio.Event()

    async def events() -> AsyncIterator[str]:
        try:
            yield "data: {}\n\n"
            await asyncio.Event().wait()
        finally:
            disconnected.set()

    @backend.post("/v1/chat/completions")
    async def complete(request: Request) -> Response:
        if (await request.json()).get("stream"):
            return StreamingResponse(events(), media_type="text/event-stream")
        return JSONResponse({"choices": []})

    path = "/v1/chat/completions"
    body = {"model": "test", "messages": [{"role": "user", "content": "Hello"}]}
    async with serve(backend) as upstream:
        settings = Settings(
            upstream_base_url=AnyHttpUrl(f"{upstream}/v1"),
            max_connections=1,
            max_keepalive_connections=1,
            pool_timeout_s=1,
        )
        async with (
            serve(create_app(settings)) as url,
            httpx.AsyncClient(base_url=url, timeout=5, trust_env=False) as client,
        ):
            async with client.stream("POST", path, json={**body, "stream": True}) as response:
                assert await anext(response.aiter_lines()) == "data: {}"
            await asyncio.wait_for(disconnected.wait(), timeout=5)
            assert (await client.post(path, json=body)).status_code == 200
