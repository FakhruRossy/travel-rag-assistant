"""Ingest-side env helpers (read os.environ directly; no dependency on app.config)."""
from __future__ import annotations

import os
from dataclasses import dataclass

DEFAULT_MODEL = "intfloat/multilingual-e5-small"  # same default as app.config
DEFAULT_DIM = 384
DEFAULT_GEMINI_MODEL = "gemini-embedding-2"
DEFAULT_GEMINI_DIM = 768  # must match vector(768) in scripts/schema_gemini.sql
PROVIDERS = ("local", "gemini")


@dataclass(frozen=True)
class Profile:
    """Everything that differs between embedding providers."""
    provider: str
    model_id: str      # stored in chunk metadata; a mismatch is refused at query time
    dim: int
    doc_table: str
    chunk_table: str
    search_fn: str
    schema_file: str


def embedding_model() -> str:
    return os.getenv("EMBEDDING_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL


def _int_env(name: str, default: int) -> int:
    raw = os.getenv(name, str(default)).strip()
    try:
        return int(raw)
    except ValueError as exc:
        raise RuntimeError(f"{name} must be an integer, got {raw!r}") from exc


def embedding_dim() -> int:
    return _int_env("EMBEDDING_DIM", DEFAULT_DIM)


def embedding_provider(value: str | None = None) -> str:
    name = (value if value is not None else os.getenv("EMBEDDING_PROVIDER", "")).strip().lower() or "local"
    if name not in PROVIDERS:
        raise RuntimeError(f"EMBEDDING_PROVIDER must be one of {PROVIDERS}, got {name!r}")
    return name


def gemini_model() -> str:
    return os.getenv("GEMINI_EMBEDDING_MODEL", "").strip() or DEFAULT_GEMINI_MODEL


def gemini_dim() -> int:
    return _int_env("GEMINI_EMBEDDING_DIM", DEFAULT_GEMINI_DIM)


def gemini_api_key() -> str:
    key = os.getenv("GEMINI_API_KEY", "").strip()
    if not key:
        raise RuntimeError("GEMINI_API_KEY is empty. Required when EMBEDDING_PROVIDER=gemini.")
    return key


def profile(provider: str | None = None) -> Profile:
    if embedding_provider(provider) == "gemini":
        return Profile("gemini", f"{gemini_model()}@{gemini_dim()}", gemini_dim(), "documents_gemini",
                       "chunks_gemini", "search_chunks_gemini", "schema_gemini.sql")
    return Profile("local", embedding_model(), embedding_dim(), "documents_v2",
                   "chunks_v2", "search_chunks_v2", "schema_hybrid.sql")


def database_url() -> str:
    url = os.getenv("DATABASE_URL", "").strip()
    if not url:
        raise RuntimeError("DATABASE_URL is empty. Fill it in .env (Supabase Session pooler URI).")
    if url.startswith(("http://", "https://")):
        raise RuntimeError(
            "DATABASE_URL is a REST URL. Use the Postgres Session pooler URI "
            "(postgresql://user:pass@host:5432/postgres)."
        )
    return url
