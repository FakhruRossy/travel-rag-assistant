"""Embed the question, run (hybrid) search on chunks_v2, return chunks + similarity + metadata."""
import json
import logging
from dataclasses import dataclass, field, replace

import psycopg
from psycopg.rows import dict_row

from app import db
from app.config import get_settings
from app.ingest import embedder
from app.rag import query
from app.rag.errors import RetrievalDBError

log = logging.getLogger(__name__)

DEFAULT_SECTION = "Umum"


@dataclass
class RetrievedChunk:
    content: str
    similarity: float  # cosine similarity (not the fused score)
    filename: str | None = None
    page: int | None = None
    section: str | None = None
    doc_title: str | None = None
    chunk_id: str | None = None
    metadata: dict = field(default_factory=dict)


def embed_question(text: str) -> list[float]:
    # No silent fallback: a wrong prefix or model would quietly ruin the ranking.
    vec = embedder.embed_query(text)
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


def search(question: str, top_k: int | None = None, hybrid: bool | None = None) -> list[RetrievedChunk]:
    """Top-k chunks in ranked order, with NO threshold applied (useful for tuning)."""
    cfg = get_settings()
    k = top_k or cfg.RETRIEVAL_TOP_K
    use_hybrid = cfg.HYBRID_SEARCH if hybrid is None else hybrid
    vec_text = "[" + ",".join(f"{x:.7f}" for x in embed_question(question)) + "]"
    ts = query.build_tsquery(question) if use_hybrid else None
    try:
        with db.get_pool().connection(timeout=10) as conn:
            with conn.cursor(row_factory=dict_row) as cur:
                cur.execute("SELECT id, filename, title FROM documents_v2")
                docs = cur.fetchall()
                cur.execute(
                    "SELECT * FROM search_chunks_v2(%s::vector, %s::text, %s::int, %s::int)",
                    (vec_text, ts, max(cfg.HYBRID_CANDIDATES, k), cfg.RRF_K),
                )
                rows = cur.fetchall()
    except psycopg.Error as exc:
        raise RetrievalDBError(type(exc).__name__) from exc
    except Exception as exc:  # pool timeout etc.
        if type(exc).__module__.startswith("psycopg"):
            raise RetrievalDBError(type(exc).__name__) from exc
        raise

    if not rows:
        log.warning("chunks_v2 returned nothing. Did you run the ingest after apply_hybrid_schema?")
    for r in rows:
        r["metadata"] = _as_dict(r.get("metadata"))
    stored = {r["metadata"].get("embedding_model") for r in rows} - {None}
    if stored and stored != {cfg.EMBEDDING_MODEL}:
        raise RuntimeError(
            f"chunks_v2 was embedded with {sorted(stored)} but EMBEDDING_MODEL={cfg.EMBEDDING_MODEL}. "
            "Fix .env or run the ingest again."
        )

    ranked = query.rank(rows, docs, question, k, package_boost=cfg.PACKAGE_BOOST,
                        day_boost=cfg.DAY_BOOST, max_per_doc=cfg.MAX_PER_DOC)
    by_id = {d["id"]: d for d in docs}
    chunks: list[RetrievedChunk] = []
    for r in ranked:
        meta = r["metadata"]
        doc = by_id.get(r["document_id"], {})
        page = meta.get("page")
        section = meta.get("section")
        chunks.append(
            RetrievedChunk(
                content=r.get("content") or "",
                similarity=float(r["similarity"]),
                filename=meta.get("filename") or doc.get("filename"),
                page=int(page) if isinstance(page, (int, float)) else None,
                section=section if section and section != "None" else DEFAULT_SECTION,
                doc_title=meta.get("doc_title") or doc.get("title"),
                chunk_id=str(r["id"]),
                metadata=meta,
            )
        )
    return chunks


def _with_scope(chunks: list[RetrievedChunk], question: str) -> list[RetrievedChunk]:
    """Tell the LLM which document each rule belongs to (general FAQ vs one package)."""
    docs = {c.filename: {"id": c.filename, "filename": c.filename, "title": c.doc_title} for c in chunks}
    named = query.detect_packages(question, list(docs.values()))
    out = []
    for i, c in enumerate(chunks):
        scope = "FAQ umum agen" if query.is_faq(docs[c.filename]) else f"khusus {c.doc_title or c.filename}"
        header = f"Cakupan: {scope}"
        if i == 0 and not named and len(docs) > 1:
            header = ("Catatan: pertanyaan tidak menyebut nama paket yang dikenali. Utamakan FAQ umum; "
                      "jika aturan tiap paket berbeda, jelaskan bedanya atau minta pengguna memilih paket.\n" + header)
        out.append(replace(c, content=f"{header}\n{c.content}"))
    return out


def retrieve(question: str, top_k: int | None = None) -> list[RetrievedChunk]:
    """Chunks for the LLM. Empty if even the best cosine similarity is below the threshold.

    The threshold gates the whole question, so keyword hits with a low cosine are not dropped.
    """
    return gate(search(question, top_k), question)


def gate(chunks: list[RetrievedChunk], question: str) -> list[RetrievedChunk]:
    """Apply the per-question threshold and add scope headers to search() results."""
    min_sim = get_settings().RETRIEVAL_MIN_SIMILARITY
    if not chunks or max(c.similarity for c in chunks) < min_sim:
        return []
    return _with_scope(chunks, question)
