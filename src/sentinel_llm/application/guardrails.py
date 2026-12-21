import asyncio
import json
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager

from pydantic import JsonValue

from sentinel_llm.application.billing import Bill
from sentinel_llm.application.cache import (
    Answer,
    CacheInfo,
    ExpiringLRU,
    SemanticCache,
    cache_scope,
    capture,
    digest,
    find,
    replay,
)
from sentinel_llm.application.chat import (
    ChatResult,
    Completion,
    EventStream,
    GatewayError,
)
from sentinel_llm.application.dispatch import Dispatcher, Trace
from sentinel_llm.application.responses import protect_json, protect_stream
from sentinel_llm.application.tool_safety import inspect_message
from sentinel_llm.domain.chat import ChatRequest
from sentinel_llm.domain.injection import detect
from sentinel_llm.domain.privacy import SECRET_FIELDS, Privacy
from sentinel_llm.domain.routing import Plan, SemanticRouter
from sentinel_llm.infrastructure.telemetry import current, stage


def _strings(value: JsonValue) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)


def _mask(value: JsonValue, privacy: Privacy, path: tuple[str, ...] = ()) -> JsonValue:
    if isinstance(value, str):
        if path and path[-1].casefold() in SECRET_FIELDS:
            return privacy.mask_key(value)
        return privacy.mask(
            value,
            allow_restore=path
            in {("messages", "user", "content"), ("messages", "user", "content", "text")},
        )
    if isinstance(value, dict):
        if path == ("messages",):
            path += (str(value["role"]),)
        return {name: _mask(item, privacy, (*path, name)) for name, item in value.items()}
    if isinstance(value, list):
        return [_mask(item, privacy, path) for item in value]
    return value


def _prepare(chat: ChatRequest) -> dict[str, JsonValue]:
    data: dict[str, JsonValue] = chat.model_dump(mode="json", exclude_unset=True)
    data.pop("restore_pii", None)
    messages = data["messages"]
    assert isinstance(messages, list)
    for message in messages:
        assert isinstance(message, dict)
        inspect_message(message)
        content = message.get("content")
        if not isinstance(content, list):
            continue
        # Adjacent text parts form one logical string for both guards.
        merged: list[JsonValue] = []
        for item in content:
            if (
                isinstance(item, dict)
                and item.get("type") in ("text", "input_text")
                and isinstance(text := item.get("text"), str)
                and merged
                and isinstance(previous := merged[-1], dict)
                and previous.get("type") == item["type"]
                and isinstance(prior := previous.get("text"), str)
                and previous.keys() == item.keys() == {"type", "text"}
            ):
                previous["text"] = prior + text
            else:
                merged.append(item)
        message["content"] = merged
    return data


def _protected(data: dict[str, JsonValue], privacy: Privacy) -> ChatRequest:
    return ChatRequest.model_validate(_mask(data, privacy))


class GuardedProvider:
    """Only masked requests can reach the transport. Maps live through stream close."""

    def __init__(
        self,
        provider: Dispatcher,
        router: SemanticRouter,
        *,
        restore: bool,
        cache: SemanticCache | None = None,
        memo_entries: int = 0,
        memo_ttl: int = 120,
    ) -> None:
        self._provider = provider
        self._router = router
        self._restore = restore
        self._cache = cache
        self._plans = ExpiringLRU[Plan](memo_entries)
        self._memo_ttl = memo_ttl

    @asynccontextmanager
    async def complete(
        self, chat: ChatRequest, info: CacheInfo, trace: Trace, bill: Bill
    ) -> AsyncIterator[ChatResult]:
        privacy = Privacy(self._restore)
        with stage("security_guardrails") as span:
            extra = chat.model_extra or {}
            if (
                len(chat.messages) <= 4
                and all(
                    isinstance(msg.content, str)
                    and len(msg.content) <= 128
                    and msg.model_fields_set <= {"role", "content"}
                    for msg in chat.messages
                )
                and set(extra) <= {"max_tokens", "temperature"}
                and all(type(value) in (int, float) for value in extra.values())
            ):
                # Avoid two executor round trips for bounded, simple text requests.
                data = _prepare(chat)
                rule = detect(_strings(data))
                masked = _protected(data, privacy)
            else:
                data = await asyncio.to_thread(_prepare, chat)
                rule, masked = await asyncio.gather(
                    asyncio.to_thread(detect, _strings(data)),
                    asyncio.to_thread(_protected, data, privacy),
                )
            span.set_attribute("security.blocked", bool(rule))
            if rule:
                raise GatewayError(
                    403, "prompt_injection", "Request blocked by security policy.", rule=rule
                )
        observation = current.get()
        last = masked.messages[-1]
        if (
            observation
            and observation.sampled
            and not info.no_store
            and not privacy.has_entities
            and last.role == "user"
            and isinstance(last.content, str)
            and len(last.content) <= 8192
        ):
            observation.question = last.content
        route_key = None
        if (
            masked.model == "auto"
            and self._cache
            and not info.no_store
            and not privacy.has_entities
            and (scope := cache_scope(masked, info.audience))
        ):
            route_key = digest(scope)
        with stage("semantic_router") as span:
            known = self._plans.get(route_key) if route_key else None
            plan = known or await self._router.plan(masked)
            span.set_attribute("sentinel.route", plan.tier)
        primary = plan.targets[0]
        trace.route = plan.tier
        trace.provider = primary.provider
        info.audience = digest([info.audience, self._provider.endpoints[primary.provider].identity])
        routed = masked.model_copy(update={"model": primary.model})
        cache = self._cache
        lookup = None
        with stage("semantic_cache") as span:
            if cache is not None and not privacy.has_entities:
                lookup = await find(cache, routed, info, plan.vector)
            span.set_attribute("cache.result", info.status)
            if info.layer:
                span.set_attribute("cache.layer", info.layer)
            if info.similarity is not None:
                span.set_attribute("cache.similarity", info.similarity)
        if lookup is not None and lookup.answer is not None:
            if route_key and not known:
                self._plans.put(route_key, plan, self._memo_ttl)
            await bill.cached(primary)
            yield replay(routed, lookup.answer)
            return
        async with self._provider.complete(routed, plan, trace, bill) as result:
            if observation and not result.cacheable:
                observation.question = ""
            if not result.cacheable or trace.fallback:
                info.status = "BYPASS"
                lookup = None
            if lookup and route_key and not known:
                self._plans.put(route_key, plan, self._memo_ttl)
            if isinstance(result, Completion):
                body = protect_json(json.loads(result.body), privacy)
                if cache is not None and lookup is not None:
                    answer = Answer()
                    answer.record(body, stream=False)
                    await answer.commit(cache, lookup)
                yield Completion(json.dumps(body, ensure_ascii=False).encode())
            else:
                events = protect_stream(result.events, privacy)
                if cache is not None and lookup is not None:
                    events = capture(events, cache, lookup)
                yield EventStream(events)
