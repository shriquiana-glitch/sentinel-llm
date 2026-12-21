"""Cache policy and OpenAI response framing, independent of the vector store."""

import hashlib
import json
import time
from collections import OrderedDict
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from typing import Protocol
from uuid import uuid4

import structlog

from sentinel_llm.application.chat import ChatResult, Completion, EventStream
from sentinel_llm.domain.chat import ChatRequest
from sentinel_llm.domain.privacy import Privacy

_MAX_ANSWER = 65536
_USAGE = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}


class ExpiringLRU[T]:
    """Event-loop confined. Reads affect eviction order but never extend expiry."""

    def __init__(self, capacity: int, clock: Callable[[], float] = time.monotonic) -> None:
        self.capacity = capacity
        self.clock = clock
        self.items: OrderedDict[str, tuple[float, T]] = OrderedDict()

    def get(self, key: str) -> T | None:
        entry = self.items.get(key)
        if entry is None:
            return None
        expires, value = entry
        if self.clock() >= expires:
            del self.items[key]
            return None
        self.items.move_to_end(key)
        return value

    def put(self, key: str, value: T, ttl: float) -> None:
        if self.capacity and ttl > 0:
            self.items[key] = (self.clock() + ttl, value)
            self.items.move_to_end(key)
            if len(self.items) > self.capacity:
                self.items.popitem(last=False)


@dataclass(slots=True)
class CacheInfo:
    audience: str
    no_store: bool = False
    status: str = "BYPASS"
    similarity: float | None = None
    layer: str | None = None

    def headers(self) -> dict[str, str]:
        headers = {"X-Cache": self.status, "Cache-Control": "no-store"}
        if self.layer and self.status == "HIT":
            headers["X-Cache-Layer"] = self.layer
        if self.similarity is not None:
            headers["X-Cache-Similarity"] = f"{self.similarity:.6f}"
        return headers


@dataclass(frozen=True, slots=True)
class Lookup:
    scope: str
    vector: list[float]
    score: float | None
    answer: str | None
    key: str = ""
    layer: str = "L2"


class SemanticCache(Protocol):
    async def lookup(self, scope: str, query: str, vector: list[float] | None = None) -> Lookup: ...

    async def store(self, lookup: Lookup, answer: str) -> None: ...


def digest(value: object) -> str:
    canonical = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def cache_scope(chat: ChatRequest, audience: str) -> tuple[str, str] | None:
    """Only the last user text may vary. All preceding turns and model options are exact."""
    data = chat.model_dump(mode="json", exclude_unset=True)
    if (
        data.get("n", 1) != 1
        or any(
            key in data
            for key in (
                "tools",
                "tool_choice",
                "functions",
                "function_call",
                "response_format",
                "audio",
                "modalities",
                "prediction",
                "web_search_options",
            )
        )
        or data.get("logprobs")
        or data.get("store")
        or chat.messages[-1].role != "user"
        or any(
            not isinstance(m.content, str)
            or m.role in {"tool", "function"}
            or m.tool_calls
            or m.function_call
            for m in chat.messages
        )
    ):
        return None
    options = data.pop("stream_options", None)
    if options is not None and (not isinstance(options, dict) or set(options) - {"include_usage"}):
        return None
    data.pop("stream", None)
    query = chat.messages[-1].content
    # Stay below the local encoder's token limit even for byte-heavy input.
    if not isinstance(query, str) or not query.strip() or len(query.encode()) > 480:
        return None
    del data["messages"][-1]["content"]
    return digest([audience, data]), query


def safe_answer(text: str) -> bool:
    return (
        0 < len(text) <= _MAX_ANSWER
        and bool(text.strip())
        and "[REDACTED" not in text
        and "[[PII_" not in text
        and Privacy(False).output(text) == text
    )


async def find(
    cache: SemanticCache, chat: ChatRequest, info: CacheInfo, vector: list[float] | None = None
) -> Lookup | None:
    if info.no_store or (scope := cache_scope(chat, info.audience)) is None:
        return None
    try:
        result = await cache.lookup(*scope, vector)
    except Exception as exc:
        structlog.get_logger().warning("cache_lookup_failed", failure=type(exc).__name__)
        return None
    info.similarity = result.score
    if result.answer is not None and not safe_answer(result.answer):
        return None
    info.status = "HIT" if result.answer is not None else "MISS"
    info.layer = result.layer if result.answer is not None else None
    return result


async def save(cache: SemanticCache, lookup: Lookup, text: str) -> None:
    if safe_answer(text):
        try:
            await cache.store(lookup, text)
        except Exception as exc:
            structlog.get_logger().warning("cache_write_failed", failure=type(exc).__name__)


def _event(body: object) -> bytes:
    return (
        "data: " + json.dumps(body, ensure_ascii=False, separators=(",", ":")) + "\n\n"
    ).encode()


def replay(chat: ChatRequest, text: str) -> ChatResult:
    common = {
        "id": f"chatcmpl-{uuid4().hex}",
        "created": int(time.time()),
        "model": chat.model,
        "object": "chat.completion.chunk" if chat.stream else "chat.completion",
    }
    if not chat.stream:
        message = {"role": "assistant", "content": text}
        choice = {"index": 0, "message": message, "finish_reason": "stop"}
        return Completion(json.dumps({**common, "choices": [choice], "usage": _USAGE}).encode())

    def chunk(delta: dict[str, str], finish: str | None = None) -> bytes:
        item = {"index": 0, "delta": delta, "finish_reason": finish}
        return _event({**common, "choices": [item]})

    async def events() -> AsyncIterator[bytes]:
        yield chunk({"role": "assistant", "content": ""})
        for offset in range(0, len(text), 64):
            yield chunk({"content": text[offset : offset + 64]})
        yield chunk({}, "stop")
        opts = (chat.model_extra or {}).get("stream_options")
        if isinstance(opts, dict) and opts.get("include_usage") is True:
            yield _event({**common, "choices": [], "usage": _USAGE})
        yield b"data: [DONE]\n\n"

    return EventStream(events())


class Answer:
    """Accept only one successful assistant text, after output protection."""

    def __init__(self) -> None:
        self.parts: list[str] = []
        self.size = 0
        self.finished = False
        self.valid = True

    def record(self, body: object, *, stream: bool) -> None:
        if not self.valid:
            return
        if not isinstance(body, dict) or "error" in body:
            self.valid = False
            return
        choices = body.get("choices")
        if stream and choices == [] and "usage" in body:
            return
        if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
            self.valid = False
            return
        choice = choices[0]
        message = choice.get("delta" if stream else "message")
        if (
            self.finished
            or choice.get("index", 0) != 0
            or choice.get("finish_reason") not in (None, "stop")
            or not isinstance(message, dict)
            or message.get("role", "assistant") != "assistant"
            or any(
                item is not None for key, item in message.items() if key not in {"role", "content"}
            )
        ):
            self.valid = False
            return
        content = message.get("content", "")
        if not isinstance(content, str) or self.size + len(content) > _MAX_ANSWER:
            self.valid = False
            return
        if content:
            self.parts.append(content)
            self.size += len(content)
        self.finished = choice.get("finish_reason") == "stop"

    async def commit(self, cache: SemanticCache, lookup: Lookup) -> None:
        if self.valid and self.finished:
            await save(cache, lookup, "".join(self.parts))


async def capture(
    events: AsyncIterator[bytes], cache: SemanticCache, lookup: Lookup
) -> AsyncIterator[bytes]:
    answer = Answer()
    async for event in events:
        if event == b"data: [DONE]\n\n":
            await answer.commit(cache, lookup)
        elif event.startswith(b"data: "):
            answer.record(json.loads(event[6:]), stream=True)
        yield event
