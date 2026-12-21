import json
from collections.abc import AsyncIterator
from dataclasses import replace
from decimal import Decimal
from typing import Annotated

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST

from sentinel_llm.application.auth import Authenticator
from sentinel_llm.application.billing import Bill
from sentinel_llm.application.cache import CacheInfo, digest
from sentinel_llm.application.chat import (
    ChatResult,
    Completion,
    EventStream,
    GatewayError,
    no_store,
)
from sentinel_llm.application.dispatch import Trace
from sentinel_llm.application.guardrails import GuardedProvider
from sentinel_llm.application.traffic import Limit, Traffic
from sentinel_llm.domain.chat import ChatRequest
from sentinel_llm.domain.finops import Principal, usd
from sentinel_llm.infrastructure.ledger import Ledger
from sentinel_llm.infrastructure.telemetry import Telemetry, stage

router = APIRouter()


@router.get("/metrics", include_in_schema=False)
async def metrics(request: Request) -> Response:
    telemetry: Telemetry = request.app.state.telemetry
    return Response(
        await telemetry.metrics.render(),
        headers={"Content-Type": CONTENT_TYPE_LATEST, "Cache-Control": "no-store"},
    )


@router.get("/healthz")
async def health() -> dict[str, str]:
    """Process liveness only. Does not trigger inference."""
    return {"status": "ok"}


def authenticate(request: Request) -> Principal:
    auth: Authenticator = request.app.state.auth
    return auth.authenticate(request.headers.getlist("authorization"))


@router.get("/v1/usage/{request_id}")
async def usage_receipt(request: Request, request_id: str) -> Response:
    user = authenticate(request)
    if not user.authenticated:
        raise GatewayError(403, "auth_required", "Receipts require authentication.")
    ledger: Ledger = request.app.state.ledger
    receipt = await ledger.receipt(user, request_id)
    if receipt is None:
        raise GatewayError(404, "receipt_not_found", "No usage record for this request.")
    headers = {"Cache-Control": "no-store", "X-Usage-Source": str(receipt["source"])}
    if receipt["cost_usd"] is not None:
        headers["X-Cost-USD"] = str(receipt["cost_usd"])
    if user.limited:
        balance = await ledger.snapshot(user)
        if balance.remaining is not None:
            headers["X-Budget-Remaining"] = usd(balance.remaining)
        if balance.warning:
            headers["X-Budget-Warning"] = "soft-limit"
    return JSONResponse(receipt, headers=headers)


async def open_completion(request: Request, chat: ChatRequest) -> AsyncIterator[ChatResult]:
    # Request-scoped dependency keeps the provider response open until ASGI finishes sending.
    provider: GuardedProvider = request.app.state.provider
    user = authenticate(request)
    # The demo can only lower this request's limit. It never edits a policy or balance.
    if request.headers.get("x-playground-budget") == "0":
        user = replace(
            user, key_policy=user.key_policy.model_copy(update={"budget_usd": Decimal(0)})
        )
    bill = Bill(request.state.request_id, user, request.app.state.ledger, request.app.state.config)
    request.state.bill = bill
    traffic: Traffic = request.app.state.traffic
    credential = request.headers.get("authorization") or request.headers.get("x-api-key")
    host = request.client.host if request.client else "anonymous"
    identity = digest(["key", credential] if credential else ["ip", host])
    if user.authenticated:
        identity = digest(["principal", user.tenant, user.key_id])
    with stage("rate_limit") as span:
        limit = await traffic.take(identity)
        request.state.limit = limit
        span.set_attribute("rate_limit.backend", limit.backend)
        if limit.retry_after:
            raise GatewayError(
                429, "rate_limit_exceeded", "Too many requests.", retry_after=str(limit.retry_after)
            )
    await bill.check()
    trace = Trace()
    request.state.routing = trace
    identity_headers = ("authorization", "x-api-key", "openai-organization", "openai-project")
    info = CacheInfo(
        audience=digest([identity, [request.headers.getlist(name) for name in identity_headers]]),
        no_store=any(no_store(item) for item in request.headers.getlist("cache-control")),
    )
    request.state.cache = info
    async with provider.complete(chat, info, trace, bill) as result:
        yield result


async def stream_events(request: Request, stream: EventStream) -> AsyncIterator[bytes]:
    try:
        async for event in stream.events:
            yield event
    except GatewayError as exc:
        # HTTP headers have already been sent. Report the failure in-band.
        request.state.error_code = exc.code
        request.state.guardrail_rule = exc.rule
        yield f"data: {json.dumps(exc.payload())}\n\n".encode()


@router.post(
    "/v1/chat/completions",
    responses={200: {"content": {"application/json": {}, "text/event-stream": {}}}},
)
async def chat_completions(
    request: Request, result: Annotated[ChatResult, Depends(open_completion)]
) -> Response:
    info: CacheInfo = request.state.cache
    limit: Limit = request.state.limit
    trace: Trace = request.state.routing
    bill: Bill = request.state.bill
    headers = {**info.headers(), **limit.headers(), **trace.headers(), **bill.headers()}
    if bill.user.authenticated:
        headers["X-Usage-Receipt"] = f"/v1/usage/{bill.request_id}"
    if isinstance(result, Completion):
        return Response(result.body, media_type="application/json", headers=headers)
    return StreamingResponse(
        stream_events(request, result),
        media_type="text/event-stream",
        headers={**headers, "Cache-Control": "no-store, no-transform", "X-Accel-Buffering": "no"},
    )
