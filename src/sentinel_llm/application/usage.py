"""Count provider usage once or tokenize reconstructed text across event boundaries."""

import json
from collections import defaultdict

from sentinel_llm.domain.chat import ChatRequest
from sentinel_llm.domain.finops import Usage
from sentinel_llm.infrastructure.tokenizer import offline_encoding


def prompt_payload(chat: ChatRequest) -> str:
    data = chat.model_dump(mode="json", exclude_unset=True, exclude={"stream", "model"})
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"))


class TokenMeter:
    def __init__(self, chat: ChatRequest, encoding: str) -> None:
        self.chat = chat
        self.encoding = encoding
        self.input: int | None = None
        self.output: int | None = None
        self.parts: dict[tuple[int, str, int], list[str]] = defaultdict(list)
        self._bytes = 0
        self._overflow = False

    def _append(self, channel: tuple[int, str, int], value: str) -> None:
        self._bytes += len(value.encode())
        if self._bytes > 1_048_576:
            self.parts.clear()
            self._overflow = True
        else:
            self.parts[channel].append(value)

    def feed(self, body: object) -> None:
        if not isinstance(body, dict):
            return
        usage = body.get("usage")
        if isinstance(usage, dict):
            # OpenAI-compatible cumulative snapshots include all earlier deltas.
            prompt = usage.get("prompt_tokens", usage.get("input_tokens"))
            completion = usage.get("completion_tokens", usage.get("output_tokens"))
            if type(prompt) is int and prompt >= 0:
                self.input = prompt
            if type(completion) is int and completion >= 0:
                self.output = completion
        choices = body.get("choices")
        if not isinstance(choices, list):
            return
        for pos, choice in enumerate(choices):
            if not isinstance(choice, dict):
                continue
            index = choice.get("index", pos)
            if not isinstance(index, int):
                continue
            message = choice.get("delta", choice.get("message"))
            if not isinstance(message, dict):
                continue
            for key in ("content", "reasoning_content", "refusal", "reasoning"):
                value = message.get(key)
                if isinstance(value, str) and value:
                    self._append((index, key, 0), value)
            calls = message.get("tool_calls")
            if not isinstance(calls, list):
                calls = [{"function": message.get("function_call")}]
            for n, call in enumerate(calls):
                if isinstance(call, dict) and isinstance(call.get("function"), dict):
                    tool_index = call.get("index", n)
                    if isinstance(tool_index, int):
                        for key in ("name", "arguments"):
                            text = call["function"].get(key)
                            if isinstance(text, str):
                                self._append((index, key, tool_index), text)

    def feed_event(self, event: bytes) -> bool:
        payload = b"\n".join(
            line[5:].strip() for line in event.splitlines() if line.startswith(b"data:")
        )
        if payload == b"[DONE]":
            return True
        if payload:
            try:
                body = json.loads(payload)
            except (ValueError, RecursionError):
                return False
            self.feed(body)
        return False

    def usage(self) -> Usage:
        if self.input is not None and self.output is not None:
            return Usage(self.input, self.output, "provider")
        encoder = None if self._overflow else offline_encoding(self.encoding)

        def count(text: str) -> int:
            return len(encoder.encode_ordinary(text)) if encoder else len(text.encode())

        prompt = self.input
        if prompt is None:
            # Chat framing varies by model. Estimate only the content the model sees.
            prompt = 3
            for message in self.chat.messages:
                prompt += 3
                for field, value in message.model_dump(mode="json", exclude_unset=True).items():
                    prompt += count(
                        value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
                    )
                    prompt += int(field == "name")
            for field, value in (self.chat.model_extra or {}).items():
                if field in {"tools", "functions", "response_format"}:
                    prompt += count(json.dumps(value, ensure_ascii=False))
        output = self.output
        if output is None:
            output = (
                self._bytes
                if self._overflow
                else sum(count("".join(parts)) for parts in self.parts.values())
            )
        return Usage(prompt, output, "estimated" if encoder else "byte_estimate")
