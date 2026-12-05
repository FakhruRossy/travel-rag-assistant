"""Embed the question, call match_chunks, return chunks + similarity + metadata."""
import json
import logging
from dataclasses import dataclass, field

import psycopg
from psycopg.rows import dict_row

from app import db
from app.config import get_settings
from app.rag.errors import RetrievalDBError

log = logging.getLogger(__name__)

# Names the Room 2 embedder might expose for a query embedding; tried in order.
# (name, takes_single_string)
_EMBEDDER_CANDIDATES = (
    ("embed_query", True),
    ("embed_texts", False),
    ("embed", False),
    ("encode_texts", False),
    ("encode", False),
)
_fallback_model = None


@dataclass
class RetrievedChunk:
    content: str
    similarity: float
    filename: str | None = None
    page: int | None = None
    section: str | None = None
    doc_title: str | None = None
    chunk_id: str | None = None
    metadata: dict = field(default_factory=dict)


def _to_list(vec) -> list[float]:
    vec = vec.tolist() if hasattr(vec, "tolist") else vec
    # A batch of one vector -> unwrap
    if len(vec) > 0 and (isinstance(vec[0], (list, tuple)) or hasattr(vec[0], "tolist")):
        vec = vec[0].tolist() if hasattr(vec[0], "tolist") else vec[0]
    return [float(x) for x in vec]


def _embed_via_room2(text: str) -> list[float] | None:
    """Use the Room 2 embedder module if a known function exists, else None."""
    try:
        from app.ingest import embedder
    except Exception as exc:  # noqa: BLE001
        log.warning("Room 2 embedder import failed: %s", type(exc).__name__)
        return None
    for name, single in _EMBEDDER_CANDIDATES:
        fn = getattr(embedder, name, None)
        if not callable(fn):
            continue
        try:
            return _to_list(fn(text if single else [text]))
        except Exception as exc:  # noqa: BLE001
            log.warning("embedder.%s failed: %s", name, type(exc).__name__)
    return None


def _embed_fallback(text: str) -> list[float]:
    """Same model and normalization as ingest, loaded lazily (query is short)."""
    global _fallback_model
    if _fallback_model is None:
        from sentence_transformers import SentenceTransformer

        _fallback_model = SentenceTransformer(get_settings().EMBEDDING_MODEL)
    return _to_list(_fallback_model.encode(text, normalize_embeddings=True))


def embed_question(text: str) -> list[float]:
    vec = _embed_via_room2(text)
    if vec is None:
        log.warning("Using fallback query embedder (same model as ingest)")
        vec = _embed_fallback(text)
    expected = get_settings().EMBEDDING_DIM
    if len(vec) != expected:
        raise RuntimeError(f"Query embedding has {len(vec)} dims, expected {expected}")
    return vec


def _as_dict(value) -> dict:
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
            return parsed if isinstance(parsed, dict) else {}
        except ValueError:
            return {}
    return {}


def _similarity(row: dict) -> float:
    if row.get("similarity") is not None:
        return float(row["similarity"])
    if row.get("distance") is not None:
        return 1.0 - float(row["distance"])
    raise RuntimeError(f"match_chunks returned no similarity column: {sorted(row)}")


def _filenames_by_doc(conn, doc_ids: list) -> dict:
    """Look up filename/title in documents for chunks whose metadata lacks them."""
    if not doc_ids:
        return {}
    rows = conn.execute(
        "SELECT id, filename, title FROM documents WHERE id = ANY(%s)", (doc_ids,)
    ).fetchall()
    return {r["id"]: r for r in rows}


def search(question: str, top_k: int | None = None) -> list[RetrievedChunk]:
    """Top-k chunks by similarity, with NO threshold applied (useful for tuning)."""
    cfg = get_settings()
    k = top_k or cfg.RETRIEVAL_TOP_K
    vec = embed_question(question)
    vec_text = "[" + ",".join(f"{x:.7f}" for x in vec) + "]"
    try:
        with db.get_pool().connection(timeout=10) as conn:
            conn.row_factory = dict_row
            rows = conn.execute(
                "SELECT * FROM match_chunks(%s::vector, %s::int)", (vec_text, k)
            ).fetchall()
            need_doc = [
                r.get("document_id")
                for r in rows
                if r.get("document_id") is not None
                and not (_as_dict(r.get("metadata")).get("filename") or r.get("filename"))
            ]
            docs = _filenames_by_doc(conn, list(set(need_doc)))
    except psycopg.Error as exc:
        raise RetrievalDBError(type(exc).__name__) from exc
    except Exception as exc:  # pool timeout etc.
        if type(exc).__module__.startswith("psycopg"):
            raise RetrievalDBError(type(exc).__name__) from exc
        raise

    chunks: list[RetrievedChunk] = []
    for r in rows:
        meta = _as_dict(r.get("metadata"))
        doc = docs.get(r.get("document_id"), {})
        page = meta.get("page")
        chunks.append(
            RetrievedChunk(
                content=r.get("content") or "",
                similarity=_similarity(r),
                filename=meta.get("filename") or r.get("filename") or doc.get("filename"),
                page=int(page) if isinstance(page, (int, float)) else None,
                section=meta.get("section"),
                doc_title=meta.get("doc_title") or doc.get("title"),
                chunk_id=str(r["id"]) if r.get("id") is not None else None,
                metadata=meta,
            )
        )
    chunks.sort(key=lambda c: c.similarity, reverse=True)
    return chunks


def retrieve(question: str, top_k: int | None = None) -> list[RetrievedChunk]:
    """Chunks at or above RETRIEVAL_MIN_SIMILARITY; empty list if none."""
    min_sim = get_settings().RETRIEVAL_MIN_SIMILARITY
    return [c for c in search(question, top_k) if c.similarity >= min_sim]
