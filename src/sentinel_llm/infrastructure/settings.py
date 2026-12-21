import re
from decimal import Decimal
from pathlib import Path
from typing import Literal, Self

from pydantic import (
    AnyHttpUrl,
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    field_validator,
    model_validator,
)
from pydantic_settings import BaseSettings, SettingsConfigDict

from sentinel_llm.domain.finops import Budget, Key, Price
from sentinel_llm.domain.routing import Target


def valid_url(url: AnyHttpUrl) -> AnyHttpUrl:
    if any(v is not None for v in (url.username, url.password, url.query, url.fragment)):
        raise ValueError("Use a provider base URL without credentials, query or fragment")
    return url


def valid_key(value: SecretStr) -> SecretStr:
    if any(not 33 <= ord(char) <= 126 for char in value.get_secret_value()):
        raise ValueError("Invalid provider key format")
    return value


class ProviderSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")
    base_url: AnyHttpUrl
    api_key: SecretStr = SecretStr("")

    _url = field_validator("base_url")(valid_url)
    _key = field_validator("api_key")(valid_key)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="SENTINEL_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        allow_inf_nan=False,
        hide_input_in_errors=True,
    )

    upstream_base_url: AnyHttpUrl = AnyHttpUrl("http://127.0.0.1:11434/v1")
    upstream_api_key: SecretStr = SecretStr("")
    otlp_endpoint: AnyHttpUrl | None = None
    trace_memory: bool = False
    receipt_batch_size: int = Field(default=64, ge=1, le=4096)
    receipt_flush_s: float = Field(default=0.1, gt=0, le=60)
    receipt_queue_size: int = Field(default=4096, ge=1, le=100000)
    hold_ttl_s: int = Field(default=900, ge=1)
    sweep_interval_s: float = Field(default=60, gt=0, le=86400)
    alert_webhook_url: AnyHttpUrl | None = Field(default=None, repr=False)
    alert_webhook_secret: SecretStr = SecretStr("")
    alert_queue_size: int = Field(default=128, ge=1, le=4096)
    alert_timeout_s: float = Field(default=3, gt=0, le=30)
    evaluation_sample_rate: float = Field(default=0.2, ge=0, le=1)
    evaluation_queue_size: int = Field(default=128, ge=1, le=4096)
    evaluation_backend: Literal["auto", "memory"] = "auto"
    judge_base_url: AnyHttpUrl | None = None
    judge_api_key: SecretStr = SecretStr("")
    judge_model: str = Field(default="qwen2.5:7b", min_length=1, max_length=128)
    judge_timeout_s: float = Field(default=15, gt=0, le=120)
    drift_window: int = Field(default=20, ge=2, le=1000)
    drift_threshold: float = Field(default=0.15, gt=0, le=1)
    auth_required: bool = False
    auth_secret: SecretStr = SecretStr("")
    tenants: dict[str, Budget] = {}
    api_keys: dict[str, Key] = {}
    database_url: SecretStr = SecretStr("sqlite+aiosqlite:///./sentinel.db")
    default_output_tokens: int = Field(default=1024, ge=1, le=1000000)
    prices: dict[str, Price] = {
        name: Price(input_usd_per_million=Decimal(0), output_usd_per_million=Decimal(0))
        for name in ("qwen2.5:0.5b", "qwen2.5:7b")
    }
    providers: dict[str, ProviderSettings] = {}
    routes: dict[str, tuple[Target, ...]] = {
        "simple": (Target(model="qwen2.5:0.5b"), Target(model="qwen2.5:7b")),
        "complex": (Target(model="qwen2.5:7b"), Target(model="qwen2.5:0.5b")),
    }
    route_examples: dict[str, tuple[str, ...]] = {
        "simple": ("Translate this sentence to English.", "Summarize this email.", "Hello"),
        "complex": (
            "Analyze the tradeoffs of a distributed system.",
            "Find the root cause of a race condition.",
            "Solve a multi-step logic problem.",
        ),
    }
    route_threshold: float = Field(default=0.76, gt=0, le=1)
    route_max_chars: int = Field(default=1400, gt=0)
    redis_url: SecretStr | None = None
    rate_capacity: int = Field(default=60, ge=1, le=1000000)
    rate_refill_per_s: float = Field(default=1.0, ge=0.001, le=1000000)
    breaker_failures: int = Field(default=3, ge=1)
    breaker_cooldown_s: float = Field(default=30, gt=0)
    probe_lease_s: float = Field(default=180, gt=0)
    max_retries: int = Field(default=0, ge=0, le=3)
    backoff_s: float = Field(default=0.1, ge=0, le=10)
    restore_pii: bool = False
    cache_enabled: bool = True
    l1_max_entries: int = Field(default=512, ge=0, le=100000)
    l1_ttl_s: int = Field(default=120, ge=1, le=86400)
    vector_memo_entries: int = Field(default=512, ge=0, le=100000)
    embedding_dir: Path = Path(".models/bge-small-en-v1.5")
    cache_threshold: float = Field(default=0.95, gt=0, le=1)
    cache_ttl_s: int = Field(default=600, gt=0)
    cache_max_entries: int = Field(default=1000, gt=0)
    qdrant_url: AnyHttpUrl | None = None
    connect_timeout_s: float = Field(default=5, gt=0)
    read_timeout_s: float = Field(default=120, gt=0)
    write_timeout_s: float = Field(default=15, gt=0)
    pool_timeout_s: float = Field(default=5, gt=0)
    max_connections: int = Field(default=100, gt=0)
    max_keepalive_connections: int = Field(default=20, ge=0)

    _url = field_validator("upstream_base_url")(valid_url)
    _key = field_validator("upstream_api_key", "judge_api_key")(valid_key)

    @field_validator("otlp_endpoint", "judge_base_url")
    @classmethod
    def validate_optional_url(cls, url: AnyHttpUrl | None) -> AnyHttpUrl | None:
        return valid_url(url) if url is not None else None

    @model_validator(mode="after")
    def validate_billing(self) -> Self:
        if self.alert_webhook_url is not None:
            url = self.alert_webhook_url
            if url.username or url.password or url.fragment:
                raise ValueError("Webhook URLs must omit credentials and fragments")
            if url.scheme != "https" and url.host not in {"localhost", "127.0.0.1", "[::1]"}:
                raise ValueError("Use HTTPS for non-loopback webhooks")
            if len(self.alert_webhook_secret.get_secret_value()) < 32:
                raise ValueError("Set a dedicated webhook secret of at least 32 characters")
        if self.api_keys or self.tenants:
            self.auth_required = True
        if self.auth_required and len(self.auth_secret.get_secret_value()) < 32:
            raise ValueError(
                "Strict authentication requires a server secret of at least 32 characters"
            )
        if not self.database_url.get_secret_value().startswith(
            ("sqlite+aiosqlite:///", "postgresql+asyncpg://")
        ):
            raise ValueError("Use an asynchronous SQLite or PostgreSQL URL")
        for name in (*self.tenants, *self.api_keys):
            if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", name) or name == "local":
                raise ValueError("Use stable tenant and key identifiers other than local")
        if any(key.tenant not in self.tenants for key in self.api_keys.values()):
            raise ValueError("API key refers to an unknown tenant")
        if len({key.digest for key in self.api_keys.values()}) != len(self.api_keys):
            raise ValueError("Duplicate API key digest")
        return self

    @model_validator(mode="after")
    def validate_pool(self) -> Self:
        if self.max_keepalive_connections > self.max_connections:
            raise ValueError("Keep-alive pool cannot exceed the connection limit")
        if "default" in self.providers or "auto" in self.routes:
            raise ValueError("Provider default and route auto are reserved")
        for name in (*self.routes, *self.providers):
            if not re.fullmatch(r"[A-Za-z0-9_-]{1,40}", name):
                raise ValueError("Use short ASCII aliases for routes and providers")
        if not {"simple", "complex"} <= self.routes.keys():
            raise ValueError("Routes must define simple and complex")
        for targets in self.routes.values():
            if not targets or len(targets) > 8 or len(set(targets)) != len(targets):
                raise ValueError("Each route must contain one to eight distinct targets")
            if any(t.provider not in self.providers and t.provider != "default" for t in targets):
                raise ValueError("Unknown route provider")
        if not self.route_examples or any(
            name not in self.routes or not examples or any(not text.strip() for text in examples)
            for name, examples in self.route_examples.items()
        ):
            raise ValueError("Provide non-empty examples for configured routes")
        return self
