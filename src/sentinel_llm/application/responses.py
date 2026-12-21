"""Protect standard JSON and fragmented OpenAI SSE responses."""

import asyncio
import json
from collections import deque
from collections.abc import AsyncIterator
from dataclasses import dataclass

from pydantic import JsonValue

from sentinel_llm.application.chat import GatewayError
from sentinel_llm.application.tool_safety import inspect_frames, inspect_message
from sentinel_llm.domain.privacy import SECRET_FIELDS, Privacy, safe_cut

type Object = dict[str, JsonValue]
type Path = tuple[str | int, ...]
_MAX_PENDING_BYTES = 1_048_576
_MAX_PENDING_CHARS = 8192


def _invalid() -> GatewayError:
    return GatewayError(
        502, "unsafe_upstream_response", "Unable to safely process provider output."
    )


@dataclass(slots=True)
class Frame:
    body: Object
    size: int
    holds: int = 0

    def encode(self) -> bytes:
        data = json.dumps(self.body, ensure_ascii=False, separators=(",", ":"))
        return f"data: {data}\n\n".encode()


@dataclass(slots=True)
class Slot:
    frame: Frame
    owner: Object
    field: str
    text: str
    restore: bool


class _Stream:
    """Hold only unresolved suffixes. Each choice and tool call has an independent path."""

    def __init__(self, privacy: Privacy) -> None:
        self.privacy = privacy
        self.frames: deque[Frame] = deque()
        self.pending: dict[Path, Slot] = {}
        self.size = 0

    def feed(self, path: Path, slot: Slot) -> None:
        prior = self.pending.pop(path, None)
        text = slot.text
        slot.owner[slot.field] = ""
        if prior:
            prior.frame.holds -= 1
            text = prior.text + text
        cut = safe_cut(text)
        if cut:
            target = prior or slot
            # Keep this slot available for the tail if there is no earlier frame.
            if prior or cut == len(text):
                target.owner[target.field] = self.privacy.output(
                    text[:cut], allow_restore=slot.restore
                )
                text = text[cut:]
        if text:
            if len(text) > _MAX_PENDING_CHARS:
                raise _invalid()
            slot.text = text
            self.pending[path] = slot
            slot.frame.holds += 1

    def finish(self, choice: int | None = None) -> None:
        for path, slot in list(self.pending.items()):
            if choice is not None and path[:2] != ("choices", choice):
                continue
            slot.owner[slot.field] = self.privacy.output(slot.text, allow_restore=slot.restore)
            slot.frame.holds -= 1
            del self.pending[path]

    def append(self, body: Object, size: int) -> None:
        self.size += size
        if self.size > _MAX_PENDING_BYTES:
            raise _invalid()
        frame = Frame(body, size)
        self.frames.append(frame)
        _clean(body, (), self.privacy, self, frame)
        choices = body.get("choices")
        if isinstance(choices, list):
            for position, choice in enumerate(choices):
                if isinstance(choice, dict) and choice.get("finish_reason") is not None:
                    self.finish(_index(choice, position))

    def ready(self) -> list[bytes]:
        result: list[bytes] = []
        while self.frames and not self.frames[0].holds:
            frame = self.frames.popleft()
            self.size -= frame.size
            result.append(frame.encode())
        return result


def _index(item: Object, fallback: int) -> int:
    index = item.get("index", fallback)
    if not isinstance(index, int) or index < 0:
        raise _invalid()
    return index


def _clean(
    value: JsonValue,
    path: Path,
    privacy: Privacy,
    stream: _Stream | None = None,
    frame: Frame | None = None,
) -> None:
    if isinstance(value, list):
        for position, item in enumerate(value):
            index = position
            if isinstance(item, dict) and path[-1:] in (("choices",), ("tool_calls",)):
                index = _index(item, position)
            if isinstance(item, str):
                value[position] = privacy.output(item)
            else:
                _clean(item, (*path, index), privacy, stream, frame)
    if not isinstance(value, dict):
        return
    for key, item in value.items():
        if key.casefold() in SECRET_FIELDS:
            value[key] = "[REDACTED_KEY]"
        elif key == "logprobs":
            # Token strings and byte arrays would duplicate unfiltered generated text.
            value[key] = None
        elif isinstance(item, str):
            visible = (
                len(path) == 3
                and path[0] == "choices"
                and path[2] in ("message", "delta")
                and key == "content"
            )
            if (
                stream is not None
                and frame is not None
                and (
                    (
                        len(path) >= 3
                        and path[0] == "choices"
                        and path[2] == "delta"
                        and key not in {"role", "id", "type", "name"}
                    )
                    or key in {"delta", "text"}
                )
            ):
                stream.feed((*path, key), Slot(frame, value, key, item, visible))
            else:
                value[key] = privacy.output(item, allow_restore=visible)
        else:
            _clean(item, (*path, key), privacy, stream, frame)


def protect_json(body: Object, privacy: Privacy) -> Object:
    choices = body.get("choices")
    if isinstance(choices, list):
        for choice in choices:
            if isinstance(choice, dict):
                for field in ("message", "delta"):
                    message = choice.get(field)
                    if isinstance(message, dict):
                        inspect_message(message, privacy)
    _clean(body, (), privacy)
    return body


async def protect_stream(events: AsyncIterator[bytes], privacy: Privacy) -> AsyncIterator[bytes]:
    stream = _Stream(privacy)
    held: list[tuple[Object, int]] = []
    buffered = 0
    async for event in events:
        # Only data carries OpenAI output. Never relay arbitrary comments or event IDs.
        lines = event.decode().split("\n")
        fields = [line[5:].removeprefix(" ") for line in lines if line.startswith("data:")]
        if not fields:
            if lines[0].startswith(":"):
                yield b": ping\n\n"
            continue
        payload = "\n".join(fields)
        if payload.strip() == "[DONE]":
            if held:
                await asyncio.to_thread(inspect_frames, held, privacy)
                for frame, size in held:
                    stream.append(frame, size)
            stream.finish()
            for complete in stream.ready():
                yield complete
            yield b"data: [DONE]\n\n"
            return
        try:
            body = json.loads(payload)
        except (ValueError, RecursionError) as exc:
            raise _invalid() from exc
        if not isinstance(body, dict):
            raise _invalid()
        choices = body.get("choices")
        if held or (
            isinstance(choices, list)
            and any(
                isinstance(choice, dict)
                and isinstance(message := choice.get(field), dict)
                and ("tool_calls" in message or "function_call" in message)
                for choice in choices
                for field in ("message", "delta")
            )
        ):
            buffered += len(event)
            if buffered + stream.size > _MAX_PENDING_BYTES or len(held) >= 2048:
                raise _invalid()
            held.append((body, len(event)))
            continue
        stream.append(body, len(event))
        for complete in stream.ready():
            yield complete
