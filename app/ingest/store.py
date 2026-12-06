"""Persist documents + chunks (pgvector) in one transaction; re-ingest replaces old rows.

Tables depend on EMBEDDING_PROVIDER (local: *_v2, gemini: *_gemini); older tables stay untouched.
"""
from __future__ import annotations

from typing import Sequence

import psycopg
from psycopg import sql
from psycopg.types.json import Jsonb

from app.ingest.chunker import Chunk
from app.ingest.env import database_url, profile

# Column-name candidates: schema.sql was written in Room 1, so we resolve names at runtime.
DOC_PK = ("id", "document_id", "doc_id")
DOC_FILENAME = ("filename", "file_name", "source", "name")
DOC_TITLE = ("title", "doc_title")
DOC_PAGES = ("page_count", "num_pages", "pages", "total_pages")
DOC_CHUNKS = ("chunk_count", "num_chunks")
META = ("metadata", "meta")
CH_FK = ("document_id", "doc_id")
CH_INDEX = ("chunk_index", "idx", "chunk_no", "position")
CH_TEXT = ("content", "text", "chunk_text", "body")
CH_PAGE = ("page", "page_number", "page_no", "page_start")
CH_SECTION = ("section", "section_title", "heading")
CH_TOKENS = ("token_count", "tokens", "n_tokens")
CH_FILENAME = ("filename", "file_name", "source")
CH_EMBED = ("embedding", "vector")


class StoreError(RuntimeError):
    pass


def to_pgvector(vec: Sequence[float]) -> str:
    """pgvector text literal, e.g. '[0.1,0.2]'. Sent as text and cast with %s::vector."""
    return "[" + ",".join(f"{x:.7g}" for x in vec) + "]"


def _columns(cur, table: str) -> dict[str, bool]:
    """Return {column: is_required} (NOT NULL, no default, not identity/generated)."""
    cur.execute(
        """SELECT column_name, is_nullable, column_default, is_identity, is_generated
           FROM information_schema.columns
           WHERE table_name = %s AND table_schema = ANY (current_schemas(false))""",
        (table,),
    )
    rows = cur.fetchall()
    if not rows:
        raise StoreError(f"Table {table!r} not found. Run: python -m scripts.apply_hybrid_schema "
                         "(with the same EMBEDDING_PROVIDER)")
    return {
        name: (nullable == "NO" and default is None and ident == "NO" and gen == "NEVER")
        for name, nullable, default, ident, gen in rows
    }


def _pick(cols: dict[str, bool], candidates: Sequence[str]) -> str | None:
    return next((c for c in candidates if c in cols), None)


def _need(cols: dict[str, bool], candidates: Sequence[str], table: str) -> str:
    col = _pick(cols, candidates)
    if col is None:
        raise StoreError(f"{table}: none of the columns {list(candidates)} exist (has {sorted(cols)})")
    return col


def _check_required(table: str, cols: dict[str, bool], used: set[str]) -> None:
    missing = sorted(c for c, req in cols.items() if req and c not in used)
    if missing:
        raise StoreError(f"{table}: required columns without a value from the ingester: {missing}")


def save_document(
    *,
    filename: str,
    doc_title: str,
    num_pages: int,
    chunks: Sequence[Chunk],
    embeddings: Sequence[Sequence[float]],
    db_url: str | None = None,
) -> int:
    """Replace the document with this filename (and its chunks). Returns chunks inserted."""
    if len(chunks) != len(embeddings):
        raise StoreError(f"{len(chunks)} chunks but {len(embeddings)} embeddings")
    prof = profile()
    dim = prof.dim
    for e in embeddings:
        if len(e) != dim:
            raise StoreError(f"Embedding has {len(e)} dims, expected {dim}")

    with psycopg.connect(db_url or database_url(), autocommit=True,
                         prepare_threshold=None, connect_timeout=15) as conn:
        with conn.cursor() as cur:
            dcols, ccols = _columns(cur, prof.doc_table), _columns(cur, prof.chunk_table)

        pk = _need(dcols, DOC_PK, "documents")
        d_fn = _need(dcols, DOC_FILENAME, "documents")
        c_fk = _need(ccols, CH_FK, "chunks")
        c_text = _need(ccols, CH_TEXT, "chunks")
        c_emb = _need(ccols, CH_EMBED, "chunks")

        doc_vals: dict[str, object] = {d_fn: filename}
        for cands, val in ((DOC_TITLE, doc_title), (DOC_PAGES, num_pages), (DOC_CHUNKS, len(chunks))):
            col = _pick(dcols, cands)
            if col:
                doc_vals[col] = val
        if (col := _pick(dcols, META)):
            doc_vals[col] = Jsonb({"filename": filename, "title": doc_title, "pages": num_pages})
        _check_required("documents", dcols, set(doc_vals) | {pk})

        chunk_cols = [c_fk, c_text, c_emb]
        optional = {
            _pick(ccols, CH_INDEX): lambda c: c.chunk_index,
            _pick(ccols, CH_PAGE): lambda c: c.page,
            _pick(ccols, CH_SECTION): lambda c: c.section,
            _pick(ccols, CH_TOKENS): lambda c: c.token_count,
            _pick(ccols, CH_FILENAME): lambda c: c.filename,
            _pick(ccols, META): lambda c: Jsonb({**c.metadata(), "embedding_model": prof.model_id}),
        }
        optional = {k: v for k, v in optional.items() if k}
        chunk_cols += list(optional)
        _check_required("chunks", ccols, set(chunk_cols) | {_pick(ccols, DOC_PK) or "id"})

        placeholders = [sql.SQL("%s::vector") if c == c_emb else sql.SQL("%s") for c in chunk_cols]
        insert_chunk = sql.SQL("INSERT INTO {} ({}) VALUES ({})").format(
            sql.Identifier(prof.chunk_table), sql.SQL(", ").join(map(sql.Identifier, chunk_cols)), sql.SQL(", ").join(placeholders))
        insert_doc = sql.SQL("INSERT INTO {} ({}) VALUES ({}) RETURNING {}").format(
            sql.Identifier(prof.doc_table), sql.SQL(", ").join(map(sql.Identifier, doc_vals)),
            sql.SQL(", ").join(sql.SQL("%s") for _ in doc_vals), sql.Identifier(pk))

        with conn.transaction():  # all-or-nothing: old data is kept if anything fails
            with conn.cursor() as cur:
                # Explicit chunk delete first, so it works even without ON DELETE CASCADE.
                cur.execute(sql.SQL("DELETE FROM {} WHERE {} IN (SELECT {} FROM {} WHERE {} = %s)").format(
                    sql.Identifier(prof.chunk_table), sql.Identifier(c_fk), sql.Identifier(pk),
                    sql.Identifier(prof.doc_table), sql.Identifier(d_fn)), (filename,))
                cur.execute(sql.SQL("DELETE FROM {} WHERE {} = %s").format(
                    sql.Identifier(prof.doc_table), sql.Identifier(d_fn)), (filename,))
                cur.execute(insert_doc, list(doc_vals.values()))
                doc_id = cur.fetchone()[0]
                rows = []
                for ch, emb in zip(chunks, embeddings):
                    row = [doc_id, ch.text, to_pgvector(emb)] + [fn(ch) for fn in optional.values()]
                    rows.append(row)
                cur.executemany(insert_chunk, rows)
    return len(chunks)
