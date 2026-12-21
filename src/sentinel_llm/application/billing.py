"""Request-scoped accounting for cache hits, model attempts and streamed responses."""

import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import structlog

from sentinel_llm.application.cache import digest
from sentinel_llm.application.chat import ChatResult, Completion, EventStream, GatewayError
from sentinel_llm.application.usage import TokenMeter, prompt_payload
from sentinel_llm.domain.chat import ChatRequest
from sentinel_llm.domain.finops import Price, Principal, Usage, usd
from sentinel_llm.domain.routing import Target
from sentinel_llm.infrastructure.ledger import Ledger, Snapshot
from sentinel_llm.infrastructure.settings import Settings
from sentinel_llm.infrastructure.telemetry import stage


class Bill:
    def __init__(self, request_id: str, user: Principal, ledger: Ledger, config: Settings) -> None:
        self.request_id = request_id
        self.user = user
        self.ledger = ledger
        self.config = config
        self.balance: Snapshot | None = None
        self.reserved = 0
        self.cohort = ""
        self.usage: Usage | None = None
        self.cost: int | None = None
        self._price: Price | None = None
        self._free_target: Target | None = None
        self._meter: TokenMeter | None = None
        self._started = False
        self._settled = False

    async def check(self) -> None:
        if self.user.limited:
            self.balance = await self.ledger.preflight(self.user)
            if self.balance.remaining == 0:
                raise GatewayError(402, "budget_exceeded", "Insufficient API key or tenant budget.")

    def headers(self) -> dict[str, str]:
        headers: dict[str, str] = {}
        if self.balance and self.balance.remaining is not None:
            headers["X-Budget-Remaining"] = usd(self.balance.remaining)
            if self.balance.warning:
                headers["X-Budget-Warning"] = "soft-limit"
        if self.usage:
            headers["X-Usage-Source"] = self.usage.source
            headers["X-Input-Tokens"] = str(self.usage.prompt)
            headers["X-Output-Tokens"] = str(self.usage.completion)
            headers["X-Cost-USD"] = usd(self.cost) if self.cost is not None else "unpriced"
        elif self._started:
            headers["X-Usage-Source"] = "pending"
            headers["X-Cost-Reserved-USD"] = usd(self.reserved)
        return headers

    async def _reserve(self, target: Target, amount: int) -> None:
        self.cohort = digest([target.provider, target.model])
        self.reserved = amount
        accepted, self.balance = await self.ledger.reserve(
            self.user,
            self.request_id,
            target.provider,
            target.model if self._price is not None else "unpriced",
            amount,
        )
        if not accepted:
            self._settled = True
            raise GatewayError(402, "budget_exceeded", "Insufficient API key or tenant budget.")

    async def cached(self, target: Target) -> None:
        self._price = self._price_for(target)
        self.cohort = digest([target.provider, target.model])
        with stage("finops_settlement") as span:
            self.balance = await self.ledger.cached(
                self.user,
                self.request_id,
                target.provider,
                target.model if self._price is not None else "unpriced",
            )
            if self.balance.remaining == 0:
                raise GatewayError(402, "budget_exceeded", "Insufficient API key or tenant budget.")
            self.usage = Usage(0, 0, "cache")
            self.cost = 0
            self._settled = True
            span.set_attribute("sentinel.usage_source", "cache")
            span.set_attribute("sentinel.cost_usd", "0")

    def _price_for(self, target: Target) -> Price | None:
        prices = self.config.prices
        price = prices.get(f"{target.provider}/{target.model}", prices.get(target.model))
        if price is None and self.user.authenticated:
            raise GatewayError(400, "unpriced_model", "Model has no configured price.")
        return price

    def _bound(self, chat: ChatRequest, price: Price) -> tuple[ChatRequest, int]:
        extra = chat.model_extra or {}
        if any(not isinstance(msg.content, str) for msg in chat.messages) or extra.get("audio"):
            raise GatewayError(400, "unsupported_billing", "Budgeted calls require text input.")
        params = [name for name in ("max_tokens", "max_completion_tokens") if name in extra]
        n = extra.get("n", 1)
        maximum = extra[params[0]] if params else self.config.default_output_tokens
        if (
            len(params) > 1
            or type(n) is not int
            or not 1 <= n <= 128
            or type(maximum) is not int
            or not 1 <= maximum <= 1000000
        ):
            raise GatewayError(400, "invalid_token_limit", "Invalid completion token limit.")
        if not params:
            chat = chat.model_copy(update={"max_tokens": maximum})
        # UTF-8 bytes and per-message headroom deliberately overestimate text input.
        prompt_bound = len(prompt_payload(chat).encode()) + 8 * len(chat.messages) + 8
        return chat, price.cost(prompt_bound, maximum * n)

    @asynccontextmanager
    async def attempt(self, chat: ChatRequest, target: Target) -> AsyncIterator[ChatRequest]:
        self._price = self._price_for(target)
        amount = 0
        if self._price and self.user.limited:
            chat, amount = self._bound(chat, self._price)
        if chat.stream and self._price is not None:
            opts = (chat.model_extra or {}).get("stream_options") or {}
            if not isinstance(opts, dict):
                raise GatewayError(400, "invalid_stream_options", "Invalid stream options.")
            chat = chat.model_copy(update={"stream_options": {**opts, "include_usage": True}})
        self._meter = TokenMeter(chat, self._price.encoding if self._price else "cl100k_base")
        self._started = False
        self._settled = False
        self._free_target = None
        try:
            if self._price is None or self._price.cost(1, 1) == 0:
                self._free_target = target
                self.cohort = digest([target.provider, target.model])
                self.reserved = 0
                self.balance = await self.ledger.snapshot(self.user)
                if self.balance.remaining == 0:
                    raise GatewayError(
                        402, "budget_exceeded", "Insufficient API key or tenant budget."
                    )
            else:
                await self._reserve(target, amount)
                self.ledger.active.add(self.request_id)
            yield chat
        finally:
            try:
                if not self._settled:
                    await asyncio.shield(self._finish(partial=True))
            finally:
                self.ledger.active.discard(self.request_id)

    async def _finish(self, partial: bool = False) -> None:
        if self._settled:
            return
        if self._started and self._meter is not None:
            usage = await asyncio.to_thread(self._meter.usage)
            if partial:
                usage = Usage(usage.prompt, usage.completion, "partial_" + usage.source)
            self.usage = usage
            self.cost = self._price.cost(usage.prompt, usage.completion) if self._price else None
            if self.user.limited and self.cost is not None and self.cost > self.reserved:
                structlog.get_logger().warning(
                    "reservation_overrun",
                    request_id=self.request_id,
                    cost_usd=usd(self.cost),
                    reserved_usd=usd(self.reserved),
                )
        await self._settle()

    async def _settle(self) -> None:
        with stage("finops_settlement") as span:
            if self._free_target is not None:
                if self.usage:
                    target = self._free_target
                    self.ledger.record_free(
                        self.user,
                        self.request_id,
                        target.provider,
                        target.model if self._price else "unpriced",
                        self.usage,
                        self.cost,
                    )
            else:
                self.balance = await self.ledger.finish(
                    self.user, self.request_id, self.usage, self.cost
                )
            if self.usage:
                span.set_attribute("gen_ai.usage.input_tokens", self.usage.prompt)
                span.set_attribute("gen_ai.usage.output_tokens", self.usage.completion)
                span.set_attribute("sentinel.usage_source", self.usage.source)
            if self.cost is not None:
                span.set_attribute("sentinel.cost_usd", usd(self.cost))
        self._settled = True

    async def track(self, result: ChatResult) -> ChatResult:
        assert self._meter is not None
        self._started = True
        if isinstance(result, Completion):
            self._meter.feed(json.loads(result.body))
            await self._finish()
            return result
        return EventStream(self._events(result.events), result.cacheable)

    async def _events(self, events: AsyncIterator[bytes]) -> AsyncIterator[bytes]:
        assert self._meter is not None
        async for event in events:
            if self._meter.feed_event(event):
                await self._finish()
            yield event
