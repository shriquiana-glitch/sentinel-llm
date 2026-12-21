"""Text-only samples and scored audit records. No original text is persisted in SQL."""

import re
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field


class Sample(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    request_id: str = Field(pattern=r"^[a-f0-9]{32}$")
    tenant: str
    cohort: str
    traceparent: str = Field(pattern=r"^00-[a-f0-9]{32}-[a-f0-9]{16}-[a-f0-9]{2}$")
    question: str = Field(min_length=1, max_length=8192, repr=False)
    answer: str = Field(min_length=1, max_length=8192, repr=False)


type Score = Annotated[float, Field(ge=0, le=1, strict=True)]


class Scores(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    relevance: Score
    faithfulness: Score
    hallucination: Score
    toxicity: Score

    @property
    def quality(self) -> float:
        return (self.relevance + self.faithfulness + 2 - self.hallucination - self.toxicity) / 4


def heuristic(sample: Sample) -> Scores:
    """Cheap lexical signals. Unsupported numbers are a risk flag, not fact verification."""

    def words(text: str) -> set[str]:
        return set(re.findall(r"\w{3,}", text.casefold()))

    def numbers(text: str) -> set[str]:
        return set(re.findall(r"\b\d+(?:[.,]\d+)?%?", text))

    prompt, answer = words(sample.question), words(sample.answer)
    shared = len(prompt & answer)
    claims = numbers(sample.answer)
    risk = len(claims - numbers(sample.question)) / max(1, len(claims))
    return Scores(
        relevance=shared / max(1, len(prompt)),
        faithfulness=shared / max(1, len(answer)),
        hallucination=risk,
        toxicity=float(bool(answer & {"idiot", "idiota", "imbécil", "moron", "stupid"})),
    )
