"""Embedding front door: EMBEDDING_PROVIDER=local (sentence-transformers) or gemini (API).

Heavy libraries are imported lazily, so the deploy image works without them.
e5 models need "query: " / "passage: " prefixes; other models get the text unchanged.
"""
from __future__ import annotations

import re
import threading

from app.ingest import gemini
from app.ingest.env import embedding_dim, embedding_model, embedding_provider

BATCH_SIZE = 16        # small batches keep RAM low under WSL 4GB
MAX_SEQ_LEN = 512      # model default is 128; raise it so 300-400 token chunks are not truncated

_model = None
_tokenizer = None
_lock = threading.Lock()


class EmbeddingDimError(RuntimeError):
    pass


def _hf_id(name: str) -> str:
    return name if "/" in name else f"sentence-transformers/{name}"


def is_e5(name: str) -> bool:
    return re.search(r"(^|[-_])e5($|[-_])", name.split("/")[-1].lower()) is not None


def add_prefix(texts: list[str], kind: str, model_name: str) -> list[str]:
    """kind is "query" or "passage"."""
    return [f"{kind}: {t}" for t in texts] if is_e5(model_name) else list(texts)


def get_model():
    """Load the model once. Fails fast if its dimension differs from EMBEDDING_DIM."""
    global _model
    if _model is None:
        with _lock:
            if _model is None:
                from sentence_transformers import SentenceTransformer

                name, expected = embedding_model(), embedding_dim()
                model = SentenceTransformer(name, device="cpu")
                model.max_seq_length = MAX_SEQ_LEN
                actual = model.get_sentence_embedding_dimension()
                if actual != expected:
                    raise EmbeddingDimError(
                        f"Model {name!r} outputs {actual} dims but EMBEDDING_DIM={expected}. "
                        "Fix .env or the model (schema uses vector(384))."
                    )
                _model = model
    return _model


def get_token_counter():
    """Token counter used for chunking: always the local model's tokenizer, so both
    providers index identical chunks. Needs the full (local) image."""
    global _tokenizer
    if _tokenizer is None:
        with _lock:
            if _tokenizer is None:
                from transformers import AutoTokenizer

                _tokenizer = AutoTokenizer.from_pretrained(_hf_id(embedding_model()))
    tk = _tokenizer
    return lambda text: len(tk(text, add_special_tokens=False, verbose=False)["input_ids"])


def embed_texts(texts: list[str], batch_size: int = BATCH_SIZE) -> list[list[float]]:
    """Encode document chunks (passages); returns L2-normalized vectors."""
    if embedding_provider() == "gemini":
        return gemini.embed_documents(texts)
    return _encode(add_prefix(texts, "passage", embedding_model()), batch_size)


def embed_query(text: str) -> list[float]:
    """Encode one search question."""
    if embedding_provider() == "gemini":
        return gemini.embed_query(text)
    return _encode(add_prefix([text], "query", embedding_model()), 1)[0]


def _encode(texts: list[str], batch_size: int) -> list[list[float]]:
    if not texts:
        return []
    model = get_model()
    vecs = model.encode(
        texts, batch_size=batch_size, normalize_embeddings=True,
        convert_to_numpy=True, show_progress_bar=False,
    )
    expected = embedding_dim()
    if vecs.ndim != 2 or vecs.shape[1] != expected:
        raise EmbeddingDimError(f"Got embeddings of shape {vecs.shape}, expected (n, {expected})")
    return vecs.tolist()
