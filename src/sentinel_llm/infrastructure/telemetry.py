"""Per-application telemetry. Omit untrusted request data and exception messages."""

import asyncio
import json
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from time import perf_counter

from opentelemetry.context import Context
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import INVALID_SPAN, Span, SpanKind, StatusCode, get_current_span
from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator
from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest

from sentinel_llm.infrastructure.settings import Settings

_W3C = TraceContextTextMapPropagator()


def outbound() -> dict[str, str]:
    carrier: dict[str, str] = {}
    _W3C.inject(carrier)
    return carrier


class Metrics:
    def __init__(self) -> None:
        registry = self.registry = CollectorRegistry()
        self.latency = Histogram(
            "sentinel_request_duration_seconds",
            "Chat duration through final byte",
            registry=registry,
            buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 30, 60, 120),
        )
        self.ttft = Histogram(
            "sentinel_ttft_seconds", "First visible text delta", registry=registry
        )
        self.cache = Counter("sentinel_cache", "Chat cache outcomes", ["result"], registry=registry)
        self.ratio = Gauge("sentinel_cache_hit_ratio", "Hits / (hits + misses)", registry=registry)
        self.blocks = Counter(
            "sentinel_security_blocks", "Security policy blocks", registry=registry
        )
        self.spend = Counter("sentinel_spend_usd", "Settled USD in this process", registry=registry)
        self.fallbacks = Counter("sentinel_fallbacks", "Chats using fallback", registry=registry)
        self.evaluations = Counter(
            "sentinel_evaluations", "Evaluation pipeline outcomes", ["result"], registry=registry
        )
        self._hits = self._lookups = 0

    def observe_cache(self, result: str) -> None:
        self.cache.labels(result).inc()
        if result in {"HIT", "MISS"}:
            self._lookups += 1
            self._hits += int(result == "HIT")
            self.ratio.set(self._hits / self._lookups)

    async def render(self) -> bytes:
        return await asyncio.to_thread(generate_latest, self.registry)


class Telemetry:
    def __init__(self, config: Settings, service: str) -> None:
        self.metrics = Metrics()
        self.provider = TracerProvider(
            resource=Resource({"service.name": service}), shutdown_on_exit=False
        )
        self.memory = InMemorySpanExporter() if config.trace_memory else None
        self.exporting = bool(self.memory or config.otlp_endpoint)
        if self.memory:
            self.provider.add_span_processor(SimpleSpanProcessor(self.memory))
        if config.otlp_endpoint:
            exporter = OTLPSpanExporter(endpoint=str(config.otlp_endpoint), timeout=3)
            self.provider.add_span_processor(BatchSpanProcessor(exporter))
        self.tracer = self.provider.get_tracer("sentinel_llm")

    @contextmanager
    def start(self, name: str, kind: SpanKind, headers: dict[str, str]) -> Iterator[Span]:
        parent = _W3C.extract(headers, context=Context())
        with self.tracer.start_as_current_span(
            name, context=parent, kind=kind, record_exception=False, set_status_on_exception=False
        ) as span:
            try:
                yield span
            except BaseException:
                span.set_status(StatusCode.ERROR)
                raise


@asynccontextmanager
async def open_telemetry(
    config: Settings, service: str = "sentinel-llm"
) -> AsyncIterator[Telemetry]:
    telemetry = Telemetry(config, service)
    try:
        yield telemetry
    finally:
        await asyncio.to_thread(telemetry.provider.shutdown)


@dataclass(slots=True)
class Observation:
    telemetry: Telemetry
    root: Span
    sampled: bool
    start: float
    question: str = ""
    answer: list[str] = field(default_factory=list)
    size: int = 0
    ttft: float | None = None

    def sent(self, chunk: bytes, stream: bool) -> None:
        if not chunk or (self.ttft is not None and not self.question):
            return
        if stream:
            if not chunk.startswith(b"data: ") or chunk == b"data: [DONE]\n\n":
                return
            chunk = chunk[6:]
        try:
            body = json.loads(chunk)
        except (ValueError, RecursionError):
            return
        choices = body.get("choices") if isinstance(body, dict) else None
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            return
        message = choices[0].get("delta" if stream else "message")
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str) or not content:
            return
        if stream and self.ttft is None:
            self.ttft = perf_counter() - self.start
            self.telemetry.metrics.ttft.observe(self.ttft)
            self.root.add_event("first_token", {"sentinel.ttft_seconds": self.ttft})
        if self.question:
            self.size += len(content)
            if len(choices) != 1 or self.size > 8192:
                self.question = ""
                self.answer.clear()
            else:
                self.answer.append(content)


current: ContextVar[Observation | None] = ContextVar("sentinel_observation", default=None)


@contextmanager
def stage(name: str, kind: SpanKind = SpanKind.INTERNAL) -> Iterator[Span]:
    observation = current.get()
    if observation is None:
        yield get_current_span()
        return
    # Without an exporter, retain HTTP roots and outbound propagation but avoid
    # allocating internal spans whose attributes would be immediately discarded.
    if kind == SpanKind.INTERNAL and not observation.telemetry.exporting:
        yield INVALID_SPAN
        return
    with observation.telemetry.tracer.start_as_current_span(
        name, kind=kind, record_exception=False, set_status_on_exception=False
    ) as span:
        try:
            yield span
        except BaseException:
            span.set_status(StatusCode.ERROR)
            raise
