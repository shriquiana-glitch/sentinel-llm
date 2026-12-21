import logging
from time import perf_counter
from uuid import uuid4

import structlog
from starlette.datastructures import MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send


def configure_logging() -> None:
    structlog.configure(
        processors=[
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            structlog.processors.JSONRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(logging.INFO),
        logger_factory=structlog.PrintLoggerFactory(),
    )


class RequestLog:
    """Measure the response through its last byte, without buffering SSE."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        start = perf_counter()
        request_id = uuid4().hex
        scope.setdefault("state", {})["request_id"] = request_id
        status = 500
        completed = False

        async def send_logged(message: Message) -> None:
            nonlocal status, completed
            if message["type"] == "http.response.start":
                status = message["status"]
                MutableHeaders(scope=message)["x-request-id"] = request_id
            await send(message)
            if message["type"] == "http.response.body" and not message.get("more_body"):
                completed = True

        try:
            await self.app(scope, receive, send_logged)
        finally:
            state = scope.get("state", {})
            trace = state.get("routing")
            bill = state.get("bill")
            usage = getattr(bill, "usage", None)
            structlog.get_logger().info(
                "http_request",
                request_id=request_id,
                tenant=bill.user.tenant if bill else None,
                key_id=bill.user.key_id if bill else None,
                cost_usd=bill.headers().get("X-Cost-USD") if bill else None,
                prompt_tokens=usage.prompt if usage else None,
                completion_tokens=usage.completion if usage else None,
                usage_source=usage.source if usage else None,
                route=getattr(scope.get("route"), "path", None),
                method=scope["method"],
                status=status,
                tier=getattr(trace, "route", None),
                provider=getattr(trace, "provider", None),
                circuit=getattr(trace, "circuit", None),
                skipped_open=getattr(trace, "skipped_open", 0),
                attempts=getattr(trace, "attempts", 0),
                fallback=getattr(trace, "fallback", False),
                rate_backend=getattr(state.get("limit"), "backend", None),
                completed=completed,
                error_code=scope.get("state", {}).get("error_code"),
                guardrail_rule=scope.get("state", {}).get("guardrail_rule"),
                cache=getattr(scope.get("state", {}).get("cache"), "status", None),
                similarity=getattr(scope.get("state", {}).get("cache"), "similarity", None),
                duration_ms=round((perf_counter() - start) * 1000, 2),
            )
