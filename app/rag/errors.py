"""Exceptions shared by the RAG modules and mapped to HTTP codes in the API."""


class RetrievalDBError(RuntimeError):
    """Database unavailable or query failed during retrieval (-> 503)."""


class LLMQuotaError(RuntimeError):
    """Every model returned 429 / quota exhausted (-> 429)."""


class LLMUnavailableError(RuntimeError):
    """Every model failed for non-quota reasons (-> 502)."""
