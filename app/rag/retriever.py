"""Embed the question, run (hybrid) search on the provider's chunk table, return chunks + metadata."""
import json
import logging
from dataclasses import dataclass, field, replace

import psycopg
from psycopg.rows import dict_row

from app import db
from app.config import get_settings
from app.ingest import embedder, env
from app.rag import ambiguity, query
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
    # Set on every chunk of an ambiguous question: the reply to use if the LLM refuses anyway
    clarify: str | None = None
    # True when the clarification must be sent instead of an LLM answer (see ambiguity.Topic)
    ask_first: bool = False


def embed_question(text: str) -> list[float]:
    # No silent fallback: a wrong prefix or model would quietly ruin the ranking.
    vec = embedder.embed_query(text)
    expected = env.profile(get_settings().provider).dim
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


def _search(question: str, top_k: int | None, hybrid: bool | None):
    """(ranked top-k, every candidate in score order, documents)."""
    cfg = get_settings()
    prof = env.profile(cfg.provider)
    k = top_k or cfg.RETRIEVAL_TOP_K
    use_hybrid = cfg.HYBRID_SEARCH if hybrid is None else hybrid
    vec_text = "[" + ",".join(f"{x:.7f}" for x in embed_question(question)) + "]"
    ts = query.build_tsquery(question) if use_hybrid else None
    try:
        with db.get_pool().connection(timeout=10) as conn:
            with conn.cursor(row_factory=dict_row) as cur:
                # Table and function names come from the fixed Profile list, never from input
                cur.execute(f"SELECT id, filename, title FROM {prof.doc_table}")
                docs = cur.fetchall()
                cur.execute(
                    f"SELECT * FROM {prof.search_fn}(%s::vector, %s::text, %s::int, %s::int)",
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
        log.warning("%s returned nothing. Did you run the ingest after applying the schema?", prof.chunk_table)
    for r in rows:
        r["metadata"] = _as_dict(r.get("metadata"))
    stored = {r["metadata"].get("embedding_model") for r in rows} - {None}
    if stored and stored != {prof.model_id}:
        raise RuntimeError(
            f"{prof.chunk_table} was embedded with {sorted(stored)} but the settings say {prof.model_id}. "
            "Fix .env or run the ingest again."
        )

    boosts = dict(package_boost=cfg.PACKAGE_BOOST, day_boost=cfg.DAY_BOOST)
    ranked = query.rank(rows, docs, question, k, max_per_doc=cfg.MAX_PER_DOC, **boosts)
    pool = query.rank(rows, docs, question, len(rows), max_per_doc=0, **boosts)
    by_id = {d["id"]: d for d in docs}
    return [_to_chunk(r, by_id) for r in ranked], [_to_chunk(r, by_id) for r in pool], docs


def _to_chunk(r: dict, by_id: dict) -> RetrievedChunk:
    meta = r["metadata"]
    doc = by_id.get(r["document_id"], {})
    page = meta.get("page")
    section = meta.get("section")
    return RetrievedChunk(
        content=r.get("content") or "",
        similarity=float(r["similarity"]),
        filename=meta.get("filename") or doc.get("filename"),
        page=int(page) if isinstance(page, (int, float)) else None,
        section=section if section and section != "None" else DEFAULT_SECTION,
        doc_title=meta.get("doc_title") or doc.get("title"),
        chunk_id=str(r["id"]),
        metadata=meta,
    )


def search(question: str, top_k: int | None = None, hybrid: bool | None = None) -> list[RetrievedChunk]:
    """Top-k chunks in ranked order, with NO threshold applied (useful for tuning)."""
    return _search(question, top_k, hybrid)[0]


def _with_scope(chunks: list[RetrievedChunk], question: str, note: str | None = None) -> list[RetrievedChunk]:
    """Tell the LLM which document each rule belongs to (general FAQ vs one package)."""
    docs = {c.filename: {"id": c.filename, "filename": c.filename, "title": c.doc_title} for c in chunks}
    named = query.detect_packages(question, list(docs.values()))
    if note is None and not named and len(docs) > 1:
        note = ("Catatan: pertanyaan tidak menyebut nama paket yang dikenali. Utamakan FAQ umum; "
                "jika aturan tiap paket berbeda, jelaskan bedanya atau minta pengguna memilih paket.")
    out = []
    for i, c in enumerate(chunks):
        scope = "FAQ umum agen" if query.is_faq(docs[c.filename]) else f"khusus {c.doc_title or c.filename}"
        header = f"Cakupan: {scope}"
        if i == 0 and note:
            header = f"{note}\n{header}"
        out.append(replace(c, content=f"{header}\n{c.content}"))
    return out


def retrieve(question: str, top_k: int | None = None) -> list[RetrievedChunk]:
    """Chunks for the LLM. Empty if even the best cosine similarity is below the threshold.

    The threshold gates the whole question, so keyword hits with a low cosine are not dropped.
    Exception (AMBIGUITY_FIX): no package named and the topic is found in package documents.
    """
    cfg = get_settings()
    ranked, pool, docs = _search(question, top_k, None)
    found = ambiguity.find(question, pool, docs) if cfg.AMBIGUITY_FIX else None
    if found is None:
        return gate(ranked, question)
    seen = {c.chunk_id for c in found.chunks}
    extra = [c for c in ranked if c.chunk_id not in seen]
    limit = max(top_k or cfg.RETRIEVAL_TOP_K, len(found.chunks))
    context = (found.chunks + extra)[:limit]
    scoped = _with_scope(context, question, note=found.note)
    return [replace(c, clarify=found.clarification, ask_first=found.ask_first) for c in scoped]


def gate(chunks: list[RetrievedChunk], question: str) -> list[RetrievedChunk]:
    """Apply the per-question threshold and add scope headers to search() results."""
    min_sim = get_settings().min_similarity
    if not chunks or max(c.similarity for c in chunks) < min_sim:
        return []
    return _with_scope(chunks, question)
