"""Every test runs without a real API key, database, model download or .env file."""
import os
import sys

import pytest

os.environ["DATABASE_URL"] = "postgresql://u:p@localhost:5432/db"
os.environ["GROQ_API_KEY"] = "test"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ.pop("GEMINI_API_KEY", None)

# Any attempt to load the real model libraries fails loudly instead of downloading
sys.modules["sentence_transformers"] = None
sys.modules["transformers"] = None
sys.modules["torch"] = None

from app.config import Settings, get_settings  # noqa: E402

Settings.model_config["env_file"] = None  # a developer's .env must not change results


@pytest.fixture(autouse=True)
def clean_state(monkeypatch):
    from app.api import ratelimit
    from app.rag import pipeline

    for name in Settings.model_fields:
        if name not in ("DATABASE_URL", "GROQ_API_KEY"):
            monkeypatch.delenv(name, raising=False)
    get_settings.cache_clear()
    pipeline._cache = None
    ratelimit.limiter._hits.clear()
    ratelimit.daily_limiter._hits.clear()
    yield
    get_settings.cache_clear()


@pytest.fixture
def settings(monkeypatch):
    """settings(RATE_LIMIT_PER_MINUTE=1) overrides variables for one test."""
    def apply(**values):
        for key, value in values.items():
            monkeypatch.setenv(key, str(value))
        get_settings.cache_clear()
        return get_settings()
    return apply
