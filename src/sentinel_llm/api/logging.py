import logging
import random
from time import perf_counter
from uuid import uuid4

import structlog
from opentelemetry.trace import SpanKind, StatusCode
from starlette.datastructures import Headers, MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from sentinel_llm.api.playground import run_key
from sentinel_llm.domain.evaluation import Sample
from sentinel_llm.domain.finops import SCALE
from sentinel_llm.infrastructure.telemetry import Observation, Telemetry, current, outbound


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

        app = scope["app"].state
        telemetry: Telemetry = app.telemetry
        headers = Headers(scope=scope)
        carrier = {"traceparent": headers.get("traceparent", "")}
        chat = scope["path"] == "/v1/chat/completions"
        name = "POST /v1/chat/completions" if chat else "gateway.http"
        with telemetry.start(name, SpanKind.SERVER, carrier) as root:
            observation = Observation(
                telemetry,
                root,
                chat and random.random() < app.config.evaluation_sample_rate,
                perf_counter(),
            )
            token = current.set(observation)
            try:
                await self._handle(scope, receive, send, observation, chat)
            finally:
                current.reset(token)

    async def _handle(
        self, scope: Scope, receive: Receive, send: Send, observation: Observation, chat: bool
    ) -> None:
        start = observation.start
        root = observation.root
        trace_id = format(root.get_span_context().trace_id, "032x")
        request_id = uuid4().hex
        root.set_attribute("sentinel.request_id", request_id)
        scope.setdefault("state", {})["request_id"] = request_id
        status = 500
        completed = False
        streaming = False
        last_byte = None

        async def send_logged(message: Message) -> None:
            nonlocal status, completed, streaming, last_byte
            if message["type"] == "http.response.start":
                status = message["status"]
                headers = MutableHeaders(scope=message)
                headers["x-request-id"] = request_id
                headers["x-trace-id"] = trace_id
                streaming = headers.get("content-type", "").startswith("text/event-stream")
            await send(message)
            if chat and status == 200 and message["type"] == "http.response.body":
                observation.sent(message.get("body", b""), streaming)
            if message["type"] == "http.response.body" and not message.get("more_body"):
                completed = True
                last_byte = perf_counter()

        try:
            await self.app(scope, receive, send_logged)
        finally:
            state = scope.get("state", {})
            trace = state.get("routing")
            bill = state.get("bill")
            usage = getattr(bill, "usage", None)
            elapsed = (last_byte or perf_counter()) - start
            error = state.get("error_code")
            root.set_attribute("http.response.status_code", status)
            root.set_attribute("sentinel.completed", completed)
            if status >= 400 or error or not completed:
                root.set_status(StatusCode.ERROR)
            if error:
                root.set_attribute("error.type", error)
            if chat:
                metrics = observation.telemetry.metrics
                metrics.latency.observe(elapsed)
                if info := state.get("cache"):
                    metrics.observe_cache(info.status)
                if error in {"prompt_injection", "unsafe_tool_call"}:
                    metrics.blocks.inc()
                if error == "prompt_injection" and scope["app"].state.notifier:
                    scope["app"].state.notifier.submit(
                        "prompt_injection",
                        request_id=request_id,
                        tenant=bill.user.tenant if bill else "local",
                    )
                if trace and trace.fallback:
                    metrics.fallbacks.inc()
                if bill and bill.cost is not None:
                    metrics.spend.inc(bill.cost / SCALE)
                if (
                    completed
                    and status == 200
                    and not error
                    and bill
                    and usage
                    and not usage.source.startswith("partial_")
                    and observation.question
                    and observation.answer
                ):
                    sample = Sample(
                        request_id=request_id,
                        tenant=bill.user.tenant,
                        cohort=bill.cohort,
                        traceparent=outbound()["traceparent"],
                        question=observation.question,
                        answer="".join(observation.answer),
                    )
                    scope["app"].state.evaluations.submit(sample)
            fields: dict[str, object] = dict(
                request_id=request_id,
                trace_id=trace_id,
                ttft_ms=round(observation.ttft * 1000, 2) if observation.ttft is not None else None,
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
                cache_layer=getattr(state.get("cache"), "layer", None),
                similarity=getattr(scope.get("state", {}).get("cache"), "similarity", None),
                duration_ms=round(elapsed * 1000, 2),
            )
            structlog.get_logger().info("http_request", **fields)
            if chat and bill and (token := Headers(scope=scope).get("x-playground-id")):
                key = run_key(token, request_id, bill.user.tenant, bill.user.key_id)
                if key:
                    public = {k: v for k, v in fields.items() if k not in {"tenant", "key_id"}}
                    scope["app"].state.ui_events.put(key, {"event": "http_request", **public}, 60)
