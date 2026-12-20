"""Admission decisions used by the HTTP endpoint and upstream dispatcher."""

from dataclasses import dataclass
from typing import Literal, Protocol

type Outcome = Literal["success", "failure", "cancel"]
type State = Literal["closed", "open", "half-open"]


@dataclass(frozen=True, slots=True)
class Limit:
    capacity: int
    remaining: int
    retry_after: int
    backend: str

    def headers(self) -> dict[str, str]:
        result = {
            "X-RateLimit-Limit": str(self.capacity),
            "X-RateLimit-Remaining": str(self.remaining),
            "X-RateLimit-Backend": self.backend,
        }
        if self.retry_after:
            result["Retry-After"] = str(self.retry_after)
        return result


@dataclass(frozen=True, slots=True)
class Permit:
    key: str
    generation: int
    state: State
    retry_after: int = 0
    remote: bool = False


class Traffic(Protocol):
    async def take(self, identity: str) -> Limit: ...

    async def acquire(self, key: str) -> Permit: ...

    async def finish(self, permit: Permit, outcome: Outcome) -> None: ...
