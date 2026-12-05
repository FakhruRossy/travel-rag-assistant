"""Application settings loaded from environment / .env."""
from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict

GROQ_BASE_URL = "https://api.groq.com/openai/v1"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    DATABASE_URL: str
    GROQ_API_KEY: str
    LLM_PROVIDER: str = "groq"
    LLM_MODEL: str = "openai/gpt-oss-120b"
    # Comma-separated, tried in order when the main model fails
    LLM_FALLBACK_MODELS: str = "openai/gpt-oss-20b,qwen/qwen3.8-27b"
    EMBEDDING_MODEL: str = "paraphrase-multilingual-MiniLM-L12-v2"
    EMBEDDING_DIM: int = 384
    LLM_MAX_TOKENS: int = 1024
    RETRIEVAL_TOP_K: int = 4  # Room 3: 5 -> 4 (Groq token budget)

    # --- Room 3 ---
    # Chunks below this cosine similarity are dropped (0 disables the filter)
    RETRIEVAL_MIN_SIMILARITY: float = 0.30
    # Rough token budget for the context block (rest of the ~6K limit is
    # system prompt + question + completion)
    CONTEXT_TOKEN_BUDGET: int = 2000
    # Answer cache (in-memory, per process)
    CACHE_TTL_SECONDS: int = 3600
    CACHE_MAX_ITEMS: int = 200
    # Requests per minute per client IP (0 disables)
    RATE_LIMIT_PER_MINUTE: int = 10
    # gpt-oss only: low | medium | high ("none" or empty = do not send)
    LLM_REASONING_EFFORT: str = "low"

    @property
    def fallback_models(self) -> list[str]:
        return [m.strip() for m in self.LLM_FALLBACK_MODELS.split(",") if m.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
