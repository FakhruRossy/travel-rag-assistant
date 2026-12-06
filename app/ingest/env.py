"""Ingest-side env helpers (read os.environ directly; no dependency on app.config)."""
from __future__ import annotations

import os

DEFAULT_MODEL = "intfloat/multilingual-e5-small"  # same default as app.config
DEFAULT_DIM = 384


def embedding_model() -> str:
    return os.getenv("EMBEDDING_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL


def embedding_dim() -> int:
    raw = os.getenv("EMBEDDING_DIM", str(DEFAULT_DIM)).strip()
    try:
        return int(raw)
    except ValueError as exc:
        raise RuntimeError(f"EMBEDDING_DIM must be an integer, got {raw!r}") from exc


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
