"""Gemini embeddings over REST (httpx only), with 429 handling.

gemini-embedding-2 has no task_type field: the task is written into the text.
Docs: https://ai.google.dev/gemini-api/docs/embeddings
"""
from __future__ import annotations

import logging
import math
import re
import time

import httpx

from app.ingest.env import gemini_api_key, gemini_dim, gemini_model
from app.rag.errors import EmbeddingQuotaError, EmbeddingUnavailableError

log = logging.getLogger(__name__)

BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
BATCH_SIZE = 20
TIMEOUT = httpx.Timeout(30.0, connect=5.0)
DAILY_RETRY_AFTER = 3600.0

# A web request must answer quickly; ingest and eval can wait for the per-minute window
INTERACTIVE = (3, 3.0)   # (attempts, longest single wait in seconds)
PATIENT = (8, 70.0)
_policy = INTERACTIVE
_client: httpx.Client | None = None


def set_patient() -> None:
    global _policy
    _policy = PATIENT


def query_text(text: str) -> str:
    return f"task: search result | query: {text}"


def document_text(text: str) -> str:
    # The chunk text already starts with "document title | section"
    return f"title: none | text: {text}"


def _get_client() -> httpx.Client:
    global _client
    if _client is None:
        _client = httpx.Client(timeout=TIMEOUT)
    return _client


def retry_delay(resp) -> float | None:
    """Wait suggested by the server: Retry-After header, else "retryDelay": "13s" in the body."""
    try:
        return float(resp.headers["retry-after"])
    except (KeyError, ValueError):
        pass
    found = re.search(r'"retryDelay"\s*:\s*"([\d.]+)s"', resp.text or "")
    return float(found.group(1)) if found else None


def _is_daily_quota(resp) -> bool:
    return "PerDay" in (resp.text or "")


def _post(method: str, body: dict, client=None) -> dict:
    http = client or _get_client()
    url = f"{BASE_URL}/models/{gemini_model()}:{method}"
    headers = {"x-goog-api-key": gemini_api_key()}  # header, so the key never shows up in URLs
    attempts, max_wait = _policy
    for attempt in range(1, attempts + 1):
        backoff = float(2 ** (attempt - 1))
        try:
            resp = http.post(url, headers=headers, json=body)
        except httpx.HTTPError as exc:
            log.warning("Gemini transport error: %s", type(exc).__name__)
            if attempt == attempts:
                raise EmbeddingUnavailableError(type(exc).__name__) from exc
            time.sleep(min(backoff, max_wait))
            continue
        if resp.status_code == 200:
            return resp.json()
        if resp.status_code == 429:
            if _is_daily_quota(resp):
                raise EmbeddingQuotaError("Gemini daily quota exhausted", DAILY_RETRY_AFTER)
            suggested = retry_delay(resp)
            wait = suggested if suggested is not None else backoff
            if attempt == attempts or wait > max_wait:
                raise EmbeddingQuotaError("Gemini rate limit (429)", max(wait, 1.0))
            log.warning("Gemini 429, retry in %.0fs (attempt %d/%d)", wait, attempt, attempts)
            time.sleep(wait)
            continue
        if resp.status_code >= 500 and attempt < attempts:
            time.sleep(min(backoff, max_wait))
            continue
        log.warning("Gemini request failed: %s %s", resp.status_code, (resp.text or "")[:300])
        raise EmbeddingUnavailableError(f"Gemini HTTP {resp.status_code}")
    raise EmbeddingUnavailableError("Gemini: no attempts left")


def _vector(item: dict) -> list[float]:
    values = (item or {}).get("values") or []
    expected = gemini_dim()
    if len(values) != expected:
        raise EmbeddingUnavailableError(f"Gemini returned {len(values)} dims, expected {expected}")
    norm = math.sqrt(sum(v * v for v in values)) or 1.0
    return [v / norm for v in values]


def _request(text: str) -> dict:
    return {
        "model": f"models/{gemini_model()}",
        "content": {"parts": [{"text": text}]},
        "output_dimensionality": gemini_dim(),
    }


def embed_query(text: str, client=None) -> list[float]:
    return _vector(_post("embedContent", _request(query_text(text)), client).get("embedding"))


def embed_documents(texts: list[str], client=None) -> list[list[float]]:
    """One request object per text, so every chunk gets its own vector."""
    out: list[list[float]] = []
    for start in range(0, len(texts), BATCH_SIZE):
        batch = texts[start:start + BATCH_SIZE]
        data = _post("batchEmbedContents", {"requests": [_request(document_text(t)) for t in batch]}, client)
        items = data.get("embeddings") or []
        if len(items) != len(batch):
            raise EmbeddingUnavailableError(f"Gemini returned {len(items)} vectors for {len(batch)} texts")
        out.extend(_vector(i) for i in items)
    return out
