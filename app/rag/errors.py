"""Exceptions shared by the RAG modules and mapped to HTTP codes in the API."""


class RetrievalDBError(RuntimeError):
    """Database unavailable or query failed during retrieval (-> 503)."""


class LLMQuotaError(RuntimeError):
    """Every model returned 429 / quota exhausted (-> 429)."""


class LLMUnavailableError(RuntimeError):
    """Every model failed for non-quota reasons (-> 502)."""


class EmbeddingQuotaError(RuntimeError):
    """Embedding API still returns 429 after retries (-> 429)."""

    def __init__(self, message: str, retry_after: float = 60.0):
        super().__init__(message)
        self.retry_after = retry_after


class EmbeddingUnavailableError(RuntimeError):
    """Embedding API failed for non-quota reasons (-> 502)."""
