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
    EMBEDDING_MODEL: str = "intfloat/multilingual-e5-small"
    EMBEDDING_DIM: int = 384
    # --- Room 4b: embedding provider ---
    EMBEDDING_PROVIDER: str = "local"  # local | gemini
    GEMINI_API_KEY: str = ""
    GEMINI_EMBEDDING_MODEL: str = "gemini-embedding-2"
    GEMINI_EMBEDDING_DIM: int = 768
    # Package not named but the rule differs per package: cover every package / ask which
    AMBIGUITY_FIX: bool = True
    LLM_MAX_TOKENS: int = 1024
    RETRIEVAL_TOP_K: int = 6  # Room 3b: 4 -> 6

    # --- Room 3 ---
    # If the BEST cosine similarity of a question is below this, nothing is returned
    # (0 disables). Scores differ per model: one threshold per provider,
    # tuned with scripts/eval_retrieval.py.
    RETRIEVAL_MIN_SIMILARITY: float = 0.80  # local: multilingual-e5-small
    RETRIEVAL_MIN_SIMILARITY_GEMINI: float = 0.0  # off until calibrated on your data
    # Rough token budget for the context block (rest of the ~6K limit is
    # system prompt + question + completion)
    CONTEXT_TOKEN_BUDGET: int = 2800
    # --- Room 3b: retrieval ---
    HYBRID_SEARCH: bool = True      # vector + full-text, fused with RRF
    RRF_K: int = 60
    HYBRID_CANDIDATES: int = 30     # candidates taken from each search before fusion
    PACKAGE_BOOST: float = 0.02     # bonus for the package named in the question (0 disables)
    DAY_BOOST: float = 0.01         # bonus for chunks containing the asked itinerary day
    MAX_PER_DOC: int = 2            # when no package is named (0 disables)
    # Answer cache (in-memory, per process)
    CACHE_TTL_SECONDS: int = 3600
    CACHE_MAX_ITEMS: int = 200
    # Requests per minute per client IP (0 disables)
    RATE_LIMIT_PER_MINUTE: int = 10
    # --- Room 4: demo / deploy ---
    # Requests per 24 h for ALL clients together, to protect the LLM quota (0 disables)
    RATE_LIMIT_PER_DAY: int = 0
    # Header set (overwritten) by the platform that holds the client IP, e.g. x-real-ip
    CLIENT_IP_HEADER: str = ""
    # Else: take the N-th X-Forwarded-For entry from the right (0 = do not read it)
    TRUSTED_PROXY_HOPS: int = 0
    # Load the embedding model at startup instead of on the first question
    PRELOAD_MODEL: bool = False
    # gpt-oss only: low | medium | high ("none" or empty = do not send)
    LLM_REASONING_EFFORT: str = "low"

    @property
    def provider(self) -> str:
        return self.EMBEDDING_PROVIDER.strip().lower() or "local"

    @property
    def min_similarity(self) -> float:
        return self.RETRIEVAL_MIN_SIMILARITY_GEMINI if self.provider == "gemini" else self.RETRIEVAL_MIN_SIMILARITY

    @property
    def fallback_models(self) -> list[str]:
        return [m.strip() for m in self.LLM_FALLBACK_MODELS.split(",") if m.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
