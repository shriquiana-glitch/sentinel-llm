"""Bounded attempts before commitment. Once yielded, a result can never be replaced."""

import asyncio
import random
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass

from opentelemetry.trace import SpanKind, StatusCode

from sentinel_llm.application.billing import Bill
from sentinel_llm.application.chat import ChatProvider, ChatResult, EventStream, GatewayError
from sentinel_llm.application.traffic import Outcome, Traffic
from sentinel_llm.domain.chat import ChatRequest
from sentinel_llm.domain.routing import Plan
from sentinel_llm.infrastructure.telemetry import stage


@dataclass(frozen=True, slots=True)
class Endpoint:
    provider: ChatProvider
    identity: str


@dataclass(slots=True)
class Trace:
    route: str = "unselected"
    provider: str = ""
    circuit: str = ""
    attempts: int = 0
    fallback: bool = False
    skipped_open: int = 0

    def headers(self) -> dict[str, str]:
        return {
            "X-Route": self.route,
            "X-Provider": self.provider,
            "X-Upstream-Attempts": str(self.attempts),
            "X-Fallback": str(self.fallback).lower(),
        }


@dataclass(slots=True)
class _Attempt:
    outcome: Outcome = "cancel"

    def observe(self, event: bytes) -> bytes:
        # Downstream SSE processing returns immediately at the terminal event.
        if any(
            line.startswith(b"data:") and line[5:].strip() == b"[DONE]"
            for line in event.splitlines()
        ):
            self.outcome = "success"
        return event

    async def prepare(self, stream: EventStream) -> EventStream:
        # A 200 and SSE comments do not prove the model has started its answer.
        initial: list[bytes] = []
        async for event in stream.events:
            initial.append(event)
            if event.startswith(b"data:") or b"\ndata:" in event:
                return EventStream(self.forward(initial, stream.events), stream.cacheable)
            if len(initial) >= 32:
                break
        raise GatewayError(
            502, "incomplete_stream", "Provider did not start streaming.", transient=True
        )

    async def forward(
        self, initial: list[bytes], events: AsyncIterator[bytes]
    ) -> AsyncIterator[bytes]:
        try:
            for event in initial:
                yield self.observe(event)
            async for event in events:
                yield self.observe(event)
            self.outcome = "success"
        except GatewayError:
            self.outcome = "failure"
            raise


class Dispatcher:
    def __init__(
        self,
        endpoints: dict[str, Endpoint],
        traffic: Traffic,
        retries: int,
        backoff: float,
        first_event_timeout: float,
    ) -> None:
        self.endpoints = endpoints
        self.traffic = traffic
        self.retries = retries
        self.backoff = backoff
        self.first_event_timeout = first_event_timeout

    @asynccontextmanager
    async def complete(
        self, chat: ChatRequest, plan: Plan, trace: Trace, bill: Bill
    ) -> AsyncIterator[ChatResult]:
        last: GatewayError | None = None
        waits: list[int] = []
        throttled: set[str] = set()
        for position, target in enumerate(plan.targets):
            endpoint = self.endpoints[target.provider]
            if endpoint.identity in throttled:
                continue
            request = chat.model_copy(update={"model": target.model})
            trace.provider = target.provider
            trace.fallback = position > 0
            for number in range(self.retries + 1):
                if number:
                    await asyncio.sleep(random.uniform(0, self.backoff * 2 ** (number - 1)))
                permit = await self.traffic.acquire(endpoint.identity)
                trace.circuit = permit.state
                if permit.retry_after:
                    trace.skipped_open += 1
                    waits.append(permit.retry_after)
                    break
                attempt = _Attempt()
                try:
                    async with AsyncExitStack() as stack:
                        prepared = await stack.enter_async_context(bill.attempt(request, target))
                        trace.attempts += 1
                        span = stack.enter_context(stage("upstream_inference", SpanKind.CLIENT))
                        span.set_attribute("gen_ai.provider.name", target.provider)
                        span.set_attribute("sentinel.attempt", trace.attempts)
                        span.set_attribute("sentinel.fallback", trace.fallback)
                        try:
                            result = await stack.enter_async_context(
                                endpoint.provider.complete(prepared)
                            )
                            if isinstance(result, EventStream):
                                try:
                                    async with asyncio.timeout(self.first_event_timeout):
                                        result = await attempt.prepare(result)
                                except TimeoutError as exc:
                                    raise GatewayError(
                                        504,
                                        "upstream_timeout",
                                        "Provider timed out.",
                                        transient=True,
                                    ) from exc
                            else:
                                attempt.outcome = "success"
                        except GatewayError as exc:
                            span.set_status(StatusCode.ERROR)
                            span.set_attribute("error.type", exc.code)
                            if not exc.transient:
                                attempt.outcome = "success"
                                raise
                            attempt.outcome = "failure"
                            last = exc
                            if exc.status == 429 or exc.retry_after:
                                throttled.add(endpoint.identity)
                                break
                            if permit.state == "half-open":
                                break
                            continue
                        # Consumer failures after this point must not start a second answer.
                        yield await bill.track(result)
                        return
                finally:
                    await self.traffic.finish(permit, attempt.outcome)
        if last is not None:
            raise last
        raise GatewayError(
            503, "circuit_open", "No provider is currently available.", retry_after=str(min(waits))
        )
