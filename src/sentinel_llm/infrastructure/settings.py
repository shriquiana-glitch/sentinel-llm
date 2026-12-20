from pathlib import Path
from typing import Self

from pydantic import AnyHttpUrl, Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="SENTINEL_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        allow_inf_nan=False,
    )

    upstream_base_url: AnyHttpUrl = AnyHttpUrl("http://127.0.0.1:11434/v1")
    upstream_api_key: SecretStr = SecretStr("")
    restore_pii: bool = False
    cache_enabled: bool = True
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

    @field_validator("upstream_base_url")
    @classmethod
    def validate_base_url(cls, url: AnyHttpUrl) -> AnyHttpUrl:
        if any(v is not None for v in (url.username, url.password, url.query, url.fragment)):
            raise ValueError("Use a provider base URL without credentials, query or fragment")
        return url

    @field_validator("upstream_api_key")
    @classmethod
    def validate_api_key(cls, value: SecretStr) -> SecretStr:
        if any(not 33 <= ord(char) <= 126 for char in value.get_secret_value()):
            raise ValueError("Invalid provider key format")
        return value

    @model_validator(mode="after")
    def validate_pool(self) -> Self:
        if self.max_keepalive_connections > self.max_connections:
            raise ValueError("Keep-alive pool cannot exceed the connection limit")
        return self
