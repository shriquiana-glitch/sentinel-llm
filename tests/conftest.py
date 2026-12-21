import os

import pytest

from sentinel_llm.infrastructure.settings import Settings


@pytest.fixture(autouse=True)
def isolated_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in tuple(os.environ):
        if name.startswith("SENTINEL_"):
            monkeypatch.delenv(name)
    monkeypatch.setitem(Settings.model_config, "env_file", None)
    # Only cache-specific tests opt into embeddings. No implicit model download.
    monkeypatch.setenv("SENTINEL_CACHE_ENABLED", "false")
    monkeypatch.setenv("SENTINEL_DATABASE_URL", "sqlite+aiosqlite:///:memory:")
