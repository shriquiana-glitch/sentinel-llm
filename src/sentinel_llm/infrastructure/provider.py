import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from time import perf_counter

import httpx
from opentelemetry.trace import get_current_span

from sentinel_llm.application.chat import (
    ChatResult,
    Completion,
    EventStream,
    GatewayError,
    no_store,
)
from sentinel_llm.domain.chat import ChatRequest
from sentinel_llm.infrastructure.settings import Settings
from sentinel_llm.infrastructure.telemetry import outbound


async def _strip_cookies(request: httpx.Request) -> None:
    # The pool is shared across callers. Provider cookies must not cross requests.
    request.headers.pop("cookie", None)


def build_client(
    settings: Settings, transport: httpx.AsyncBaseTransport | None
) -> httpx.AsyncClient:
    headers = {"Accept-Encoding": "identity"}
    if key := settings.upstream_api_key.get_secret_value():
        headers["Authorization"] = f"Bearer {key}"
    return httpx.AsyncClient(
        base_url=str(settings.upstream_base_url).rstrip("/") + "/",
        headers=headers,
        trust_env=False,
        follow_redirects=False,
        event_hooks={"request": [_strip_cookies]},
        timeout=httpx.Timeout(
            connect=settings.connect_timeout_s,
            read=settings.read_timeout_s,
            write=settings.write_timeout_s,
            pool=settings.pool_timeout_s,
        ),
        limits=httpx.Limits(
            max_connections=settings.max_connections,
            max_keepalive_connections=settings.max_keepalive_connections,
        ),
        transport=transport,
    )


def _status_error(response: httpx.Response) -> GatewayError:
    status = response.status_code
    if status in {429, 503}:
        retry = response.headers.get("retry-after", "")
        return GatewayError(
            status,
            "rate_limit_error" if status == 429 else "upstream_unavailable",
            "Provider temporarily unavailable.",
            retry_after=retry if retry.isascii() and retry.isdigit() else None,
            transient=True,
        )
    if status in {400, 404, 413, 422}:
        return GatewayError(status, "upstream_rejected", "Provider rejected the chat request.")
    if status in {408, 504}:
        return GatewayError(504, "upstream_timeout", "Provider timed out.", transient=True)
    return GatewayError(502, "upstream_error", "Provider request failed.", transient=status >= 500)


def _transport_error(error: httpx.HTTPError) -> GatewayError:
    if isinstance(error, httpx.PoolTimeout):
        return GatewayError(503, "gateway_busy", "Connection pool exhausted.")
    if isinstance(error, httpx.TimeoutException):
        return GatewayError(504, "upstream_timeout", "Provider timed out.", transient=True)
    return GatewayError(502, "upstream_unavailable", "Provider connection failed.", transient=True)


def _invalid_response() -> GatewayError:
    return GatewayError(502, "invalid_upstream_response", "Invalid provider response.")


async def _events(response: httpx.Response) -> AsyncIterator[bytes]:
    # A failed read must never splice an error into a partial event.
    lines: list[str] = []
    try:
        async for line in response.aiter_lines():
            if line:
                lines.append(line)
                continue
            if not lines:
                continue
            done = any(item.startswith("data:") and item[5:].strip() == "[DONE]" for item in lines)
            yield ("\n".join(lines) + "\n\n").encode()
            if done:
                return
            lines.clear()
    except httpx.HTTPError as exc:
        raise _transport_error(exc) from exc
    raise GatewayError(
        502, "incomplete_stream", "Provider stream ended unexpectedly.", transient=True
    )


class OpenAIProvider:
    def __init__(self, client: httpx.AsyncClient) -> None:
        self._client = client

    @asynccontextmanager
    async def complete(self, chat: ChatRequest) -> AsyncIterator[ChatResult]:
        accept = "text/event-stream" if chat.stream else "application/json"
        try:
            started = perf_counter()
            async with self._client.stream(
                "POST",
                "chat/completions",
                headers={"Accept": accept, **outbound()},
                json=chat.model_dump(mode="json", exclude_unset=True),
            ) as response:
                span = get_current_span()
                span.set_attribute("upstream.headers_seconds", perf_counter() - started)
                span.set_attribute("http.response.status_code", response.status_code)
                if response.status_code != 200:
                    raise _status_error(response)
                media_type = response.headers.get("content-type", "").partition(";")[0].strip()
                if media_type.lower() != accept:
                    raise _invalid_response()
                cacheable = not no_store(response.headers.get("cache-control", ""))
                if chat.stream:
                    yield EventStream(_events(response), cacheable)
                else:
                    body = await response.aread()
                    try:
                        result = json.loads(body)
                    except ValueError as exc:
                        raise _invalid_response() from exc
                    if not isinstance(result, dict) or not isinstance(result.get("choices"), list):
                        raise _invalid_response()
                    yield Completion(body, cacheable)
        except httpx.HTTPError as exc:
            raise _transport_error(exc) from exc
