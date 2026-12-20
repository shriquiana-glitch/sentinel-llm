import json
from collections.abc import AsyncIterator
from typing import Annotated

from fastapi import APIRouter, Depends, Request
from fastapi.responses import Response, StreamingResponse

from sentinel_llm.application.cache import CacheInfo, digest
from sentinel_llm.application.chat import (
    ChatResult,
    Completion,
    EventStream,
    GatewayError,
    no_store,
)
from sentinel_llm.application.guardrails import GuardedProvider
from sentinel_llm.domain.chat import ChatRequest

router = APIRouter()


@router.get("/healthz")
async def health() -> dict[str, str]:
    """Process liveness only. Does not trigger inference."""
    return {"status": "ok"}


async def open_completion(request: Request, chat: ChatRequest) -> AsyncIterator[ChatResult]:
    # Request-scoped dependency keeps the provider response open until ASGI finishes sending.
    provider: GuardedProvider = request.app.state.provider
    identity_headers = ("authorization", "x-api-key", "openai-organization", "openai-project")
    info = CacheInfo(
        audience=digest([request.headers.getlist(name) for name in identity_headers]),
        no_store=any(no_store(item) for item in request.headers.getlist("cache-control")),
    )
    request.state.cache = info
    async with provider.complete(chat, info) as result:
        yield result


async def stream_events(request: Request, stream: EventStream) -> AsyncIterator[bytes]:
    try:
        async for event in stream.events:
            yield event
    except GatewayError as exc:
        # HTTP headers have already been sent. Report the failure in-band.
        request.state.error_code = exc.code
        yield f"data: {json.dumps(exc.payload())}\n\n".encode()


@router.post(
    "/v1/chat/completions",
    responses={200: {"content": {"application/json": {}, "text/event-stream": {}}}},
)
async def chat_completions(
    request: Request, result: Annotated[ChatResult, Depends(open_completion)]
) -> Response:
    info: CacheInfo = request.state.cache
    headers = info.headers()
    if isinstance(result, Completion):
        return Response(result.body, media_type="application/json", headers=headers)
    return StreamingResponse(
        stream_events(request, result),
        media_type="text/event-stream",
        headers={**headers, "Cache-Control": "no-store, no-transform", "X-Accel-Buffering": "no"},
    )
