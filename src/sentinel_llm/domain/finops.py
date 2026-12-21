"""Credential policy and fixed-point USD accounting."""

import hashlib
import hmac
from dataclasses import dataclass
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, SecretStr

SCALE = 10**12


def usd(units: int) -> str:
    return format(Decimal(units) / SCALE, "f")


def signature(token: str, secret: SecretStr) -> str:
    return hmac.new(secret.get_secret_value().encode(), token.encode(), hashlib.sha256).hexdigest()


class Budget(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    budget_usd: Decimal | None = Field(default=None, ge=0, lt=9_000_000, decimal_places=12)
    soft_limit: Decimal = Field(default=Decimal("0.8"), gt=0, le=1)
    enabled: bool = True

    @property
    def limit(self) -> int | None:
        return int(self.budget_usd * SCALE) if self.budget_usd is not None else None


class Key(Budget):
    tenant: str
    digest: str = Field(pattern="^[a-f0-9]{64}$", repr=False)


class Price(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    input_usd_per_million: Decimal = Field(ge=0, le=100000, decimal_places=6)
    output_usd_per_million: Decimal = Field(ge=0, le=100000, decimal_places=6)
    encoding: Literal["cl100k_base", "o200k_base"] = "cl100k_base"

    def cost(self, prompt: int, completion: int) -> int:
        return prompt * int(self.input_usd_per_million * 1_000_000) + completion * int(
            self.output_usd_per_million * 1_000_000
        )


@dataclass(frozen=True, slots=True)
class Principal:
    tenant: str
    key_id: str
    tenant_policy: Budget
    key_policy: Budget
    authenticated: bool = True

    @property
    def accounts(self) -> tuple[tuple[str, Budget], ...]:
        return (
            (f"tenant:{self.tenant}", self.tenant_policy),
            (f"key:{self.tenant}:{self.key_id}", self.key_policy),
        )

    @property
    def limited(self) -> bool:
        return any(policy.limit is not None for _, policy in self.accounts)


@dataclass(frozen=True, slots=True)
class Usage:
    prompt: int
    completion: int
    source: str
