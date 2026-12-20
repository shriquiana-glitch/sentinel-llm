from collections.abc import AsyncIterator
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass
from typing import Protocol

from sentinel_llm.domain.chat import ChatRequest


@dataclass(frozen=True, slots=True)
class Completion:
    body: bytes
    cacheable: bool = True


@dataclass(frozen=True, slots=True)
class EventStream:
    events: AsyncIterator[bytes]
    cacheable: bool = True


def no_store(value: str) -> bool:
    return any(item.partition("=")[0].strip().casefold() == "no-store" for item in value.split(","))


type ChatResult = Completion | EventStream


class ChatProvider(Protocol):
    def complete(self, chat: ChatRequest) -> AbstractAsyncContextManager[ChatResult]: ...


class GatewayError(Exception):
    def __init__(
        self,
        status: int,
        code: str,
        message: str,
        *,
        retry_after: str | None = None,
        rule: str | None = None,
        transient: bool = False,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message
        self.retry_after = retry_after
        self.rule = rule
        self.transient = transient

    def payload(self) -> dict[str, dict[str, str | None]]:
        return {
            "error": {
                "message": self.message,
                "type": "invalid_request_error"
                if self.status in {400, 404, 413, 422}
                else self.code,
                "param": None,
                "code": self.code,
            }
        }
