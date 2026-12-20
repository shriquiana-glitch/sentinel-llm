import json
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from uuid import UUID

import httpx
import pytest
from pydantic import AnyHttpUrl, SecretStr, ValidationError

from sentinel_llm.infrastructure.settings import Settings
from sentinel_llm.main import create_app

PATH = "/v1/chat/completions"
CHAT = {"model": "local", "messages": [{"role": "user", "content": "private message"}]}


@asynccontextmanager
async def gateway(
    handler: Callable[[httpx.Request], httpx.Response],
) -> AsyncIterator[httpx.AsyncClient]:
    settings = Settings(
        upstream_base_url=AnyHttpUrl("https://provider.example/api/v1/"),
        upstream_api_key=SecretStr("provider-secret"),
    )
    app = create_app(settings, transport=httpx.MockTransport(handler))
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://gateway"
        ) as client,
    ):
        yield client


async def test_json_proxy(capsys: pytest.CaptureFixture[str]) -> None:
    payload = {
        **CHAT,
        "temperature": 0.2,
        "vendor_option": {"enabled": True},
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": "private message"}]},
            {"role": "assistant", "content": None, "tool_calls": [{"id": "abc"}]},
            {"role": "tool", "content": "ok", "tool_call_id": "abc"},
        ],
    }
    answer = {
        "id": "chatcmpl-1",
        "choices": [{"message": {"content": "private answer"}}],
        "usage": {"total_tokens": 12},
    }

    def handle(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert str(request.url) == "https://provider.example/api/v1/chat/completions"
        assert request.headers["authorization"] == "Bearer provider-secret"
        assert "x-private" not in request.headers
        assert json.loads(request.content) == payload
        return httpx.Response(200, json=answer, headers={"set-cookie": "secret=private"})

    async with gateway(handle) as client:
        response = await client.post(
            PATH, json=payload, headers={"Authorization": "Bearer caller", "X-Private": "a"}
        )
    assert response.status_code == 200
    assert response.json() == answer
    assert "set-cookie" not in response.headers
    log = capsys.readouterr().out
    assert all(s not in log for s in ("private", "caller", "provider-secret"))
    record = json.loads(log)
    assert record["request_id"] == response.headers["x-request-id"]
    assert UUID(record["request_id"]).version == 4
    assert record["completed"] and record["route"] == PATH


@pytest.mark.parametrize(
    "invalid",
    [
        {"messages": []},
        {"model": "   "},
        {"stream": "false"},
        {"messages": [{"role": "bad", "content": "private"}]},
        {"messages": [{"role": "user"}]},
        {"messages": [{"role": "tool", "content": "x"}]},
    ],
)
async def test_invalid_requests_never_leave_gateway(invalid: dict[str, object]) -> None:
    def unexpected(_: httpx.Request) -> httpx.Response:
        pytest.fail("Unexpected provider request")

    async with gateway(unexpected) as client:
        response = await client.post(PATH, json={**CHAT, **invalid})
    assert response.status_code == 400
    assert response.json()["error"]["type"] == "invalid_request_error"
    assert "private" not in response.text


@pytest.mark.parametrize(
    ("status", "expected"),
    [
        (302, 502),
        (401, 502),
        (400, 400),
        (429, 429),
        (500, 502),
        (503, 503),
        (504, 504),
    ],
)
async def test_stream_status_before_headers(status: int, expected: int) -> None:
    def handle(_: httpx.Request) -> httpx.Response:
        return httpx.Response(status, text="sensitive", headers={"Retry-After": "10"})

    async with gateway(handle) as client:
        response = await client.post(PATH, json={**CHAT, "stream": True})
    assert response.status_code == expected
    assert response.json()["error"]["code"]
    assert "sensitive" not in response.text
    assert response.headers.get("retry-after") == ("10" if status in {429, 503} else None)


@pytest.mark.parametrize(
    ("failure", "status"),
    [(httpx.ReadTimeout, 504), (httpx.PoolTimeout, 503), (httpx.ConnectError, 502)],
)
async def test_network_errors(failure: type[httpx.RequestError], status: int) -> None:
    def handle(_: httpx.Request) -> httpx.Response:
        raise failure("private info")

    async with gateway(handle) as client:
        response = await client.post(PATH, json=CHAT)
    assert response.status_code == status
    assert "private" not in response.text


@pytest.mark.parametrize(("stream", "body"), [(False, "{"), (False, "{}"), (True, "{}")])
async def test_invalid_upstream_response(stream: bool, body: str) -> None:
    def handle(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text=body, headers={"content-type": "application/json"})

    async with gateway(handle) as client:
        response = await client.post(PATH, json={**CHAT, "stream": stream})
    assert response.status_code == 502


class Chunks(httpx.AsyncByteStream):
    def __init__(self, ending: str) -> None:
        self.closed = False
        self.ending = ending

    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield b': ping\r\n\r\ndata: {"delta":"\xc3'
        yield b'\xb1 "}\r\n\r'
        yield b"\ndata: "
        if self.ending == "success":
            yield b"[DONE]\n\n"
        elif self.ending == "timeout":
            raise httpx.ReadTimeout("private")

    async def aclose(self) -> None:
        self.closed = True


@pytest.mark.parametrize("ending", ["success", "timeout", "eof"])
async def test_sse_boundaries_and_cleanup(ending: str) -> None:
    chunks = Chunks(ending)

    def handle(request: httpx.Request) -> httpx.Response:
        assert request.headers["accept"] == "text/event-stream"
        assert json.loads(request.content)["stream"] is True
        return httpx.Response(200, stream=chunks, headers={"content-type": "text/event-stream"})

    async with gateway(handle) as client:
        response = await client.post(PATH, json={**CHAT, "stream": True})
        assert chunks.closed
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["x-accel-buffering"] == "no"
    prefix = ': ping\n\ndata: {"delta":"ñ "}\n\n'
    assert response.text.startswith(prefix)
    tail = response.text.removeprefix(prefix)
    if ending == "success":
        assert tail == "data: [DONE]\n\n"
    else:
        assert "[DONE]" not in tail and "private" not in tail
        code = json.loads(tail.removeprefix("data: "))["error"]["code"]
        assert code == ("upstream_timeout" if ending == "timeout" else "incomplete_stream")


def test_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SENTINEL_UPSTREAM_API_KEY", "secret-key")
    assert "secret-key" not in repr(Settings())
    with pytest.raises(ValidationError):
        Settings(connect_timeout_s=0)
    with pytest.raises(ValidationError):
        Settings(max_connections=1, max_keepalive_connections=2)
    with pytest.raises(ValidationError):
        Settings(upstream_base_url=AnyHttpUrl("http://user:pass@localhost/v1"))
