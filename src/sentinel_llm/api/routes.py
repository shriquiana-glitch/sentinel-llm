import json
from collections.abc import AsyncIterator
from typing import Annotated

from fastapi import APIRouter, Depends, Request
from fastapi.responses import Response, StreamingResponse

from sentinel_llm.application.chat import (
    ChatProvider,
    ChatResult,
    Completion,
    EventStream,
    GatewayError,
)
from sentinel_llm.domain.chat import ChatRequest

router = APIRouter()


@router.get("/healthz")
async def health() -> dict[str, str]:
    """Process liveness only. Does not trigger inference."""
    return {"status": "ok"}


async def open_completion(request: Request, chat: ChatRequest) -> AsyncIterator[ChatResult]:
    # Request-scoped dependency keeps the provider response open until ASGI finishes sending.
    provider: ChatProvider = request.app.state.provider
    async with provider.complete(chat) as result:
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
    if isinstance(result, Completion):
        return Response(result.body, media_type="application/json")
    return StreamingResponse(
        stream_events(request, result),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no"},
    )
