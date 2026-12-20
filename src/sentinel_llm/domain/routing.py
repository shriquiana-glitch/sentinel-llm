"""Route selection over masked text. No endpoint comes from a request."""

import asyncio
import math
import re
from dataclasses import dataclass
from typing import Protocol

import structlog
from pydantic import BaseModel, ConfigDict, Field

from sentinel_llm.domain.chat import ChatRequest


class Target(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    provider: str = Field(default="default", pattern=r"^[a-zA-Z0-9_-]{1,40}$")
    model: str = Field(min_length=1, pattern=r"\S")


class Embeddings(Protocol):
    async def vector(self, text: str) -> list[float]: ...


@dataclass(frozen=True, slots=True)
class Plan:
    tier: str
    targets: tuple[Target, ...]
    vector: list[float] | None = None


_COMPLEX = re.compile(
    r"\b(?:debug|diagnose|implement|refactor|architect(?:ure)?|prove|optimize|"
    r"depura|diagnostica|implementa|arquitectura|demuestra|optimiza)\b|\x60{3}",
    re.IGNORECASE,
)


def cosine(left: list[float], right: list[float]) -> float:
    return math.sumprod(left, right) / (math.hypot(*left) * math.hypot(*right))


class SemanticRouter:
    def __init__(
        self,
        routes: dict[str, tuple[Target, ...]],
        examples: dict[str, tuple[str, ...]],
        embeddings: Embeddings,
        threshold: float,
        max_chars: int,
    ) -> None:
        self.routes = routes
        self.examples = examples
        self.embeddings = embeddings
        self.threshold = threshold
        self.max_chars = max_chars
        self._anchors: list[tuple[str, list[float]]] = []
        self._lock = asyncio.Lock()

    async def _classify(self, text: str) -> tuple[str, list[float] | None]:
        try:
            async with self._lock:
                if not self._anchors:
                    self._anchors = [
                        (tier, await self.embeddings.vector(example))
                        for tier, examples in self.examples.items()
                        for example in examples
                    ]
            vector = await self.embeddings.vector(text)
            score, best = max((cosine(vector, anchor), tier) for tier, anchor in self._anchors)
            return (best if score >= self.threshold else "simple"), vector
        except Exception as exc:
            structlog.get_logger().warning("router_heuristic", failure=type(exc).__name__)
            return "simple", None

    async def plan(self, chat: ChatRequest) -> Plan:
        if chat.model != "auto":
            if chat.model in self.routes:
                return Plan(chat.model, self.routes[chat.model])
            return Plan("explicit", (Target(model=chat.model),))
        last = chat.messages[-1].content
        if (
            not isinstance(last, str)
            or any(not isinstance(m.content, str) for m in chat.messages)
            or (chat.model_extra or {}).get("tools")
            or sum(len(m.content or "") for m in chat.messages) > self.max_chars
            or _COMPLEX.search(last)
        ):
            return Plan("complex", self.routes["complex"])
        tier, vector = await self._classify(last)
        return Plan(tier, self.routes[tier], vector)
