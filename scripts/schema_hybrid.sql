-- Room 3b: hybrid retrieval. Idempotent. Only creates NEW objects;
-- documents / chunks / match_chunks (used by older branches) are not touched.
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS documents_v2 (
    id          BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    filename    TEXT NOT NULL,
    title       TEXT,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS chunks_v2 (
    id           BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    document_id  BIGINT NOT NULL REFERENCES documents_v2(id) ON DELETE CASCADE,
    content      TEXT NOT NULL,
    embedding    vector(384) NOT NULL,
    metadata     JSONB NOT NULL DEFAULT '{}'::jsonb,
    fts          TSVECTOR GENERATED ALWAYS AS
                 (to_tsvector('simple'::regconfig, translate(content, '-–—/', '    '))) STORED,
    created_at   TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS chunks_v2_document_id_idx ON chunks_v2 (document_id);
CREATE INDEX IF NOT EXISTS chunks_v2_embedding_hnsw_idx ON chunks_v2 USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS chunks_v2_fts_idx ON chunks_v2 USING gin (fts);

-- Block Supabase REST access (anon key). The table owner used by the app is not affected.
ALTER TABLE documents_v2 ENABLE ROW LEVEL SECURITY;
ALTER TABLE chunks_v2 ENABLE ROW LEVEL SECURITY;

-- Candidates from vector search and (if query_ts is not null) full-text search.
-- RRF score = 1/(rrf_k + vec_rank) + 1/(rrf_k + kw_rank); boosts are applied in Python.
CREATE OR REPLACE FUNCTION search_chunks_v2(
    query_embedding vector(384),
    query_ts        TEXT,
    candidate_count INT DEFAULT 30,
    rrf_k           INT DEFAULT 60
)
RETURNS TABLE (
    id BIGINT, document_id BIGINT, content TEXT, metadata JSONB,
    similarity DOUBLE PRECISION, vec_rank BIGINT, kw_rank BIGINT, rrf_score DOUBLE PRECISION
)
LANGUAGE sql STABLE
AS $$
    WITH vec AS (
        SELECT v.id, row_number() OVER (ORDER BY v.dist, v.id) AS r
        FROM (SELECT c.id, c.embedding <=> query_embedding AS dist
              FROM chunks_v2 c
              ORDER BY c.embedding <=> query_embedding
              LIMIT candidate_count) v
    ),
    kw AS (
        SELECT k.id, row_number() OVER (ORDER BY k.score DESC, k.id) AS r
        FROM (SELECT c.id, ts_rank_cd(c.fts, to_tsquery('simple', query_ts), 1) AS score
              FROM chunks_v2 c
              WHERE c.fts @@ to_tsquery('simple', query_ts)
              ORDER BY score DESC, c.id
              LIMIT candidate_count) k
    ),
    ids AS (SELECT vec.id FROM vec UNION SELECT kw.id FROM kw)
    SELECT c.id, c.document_id, c.content, c.metadata,
           (1 - (c.embedding <=> query_embedding))::double precision,
           vec.r, kw.r,
           (COALESCE(1.0 / (rrf_k + vec.r), 0) + COALESCE(1.0 / (rrf_k + kw.r), 0))::double precision
    FROM ids
    JOIN chunks_v2 c ON c.id = ids.id
    LEFT JOIN vec ON vec.id = ids.id
    LEFT JOIN kw ON kw.id = ids.id
    ORDER BY 8 DESC, 1;
$$;
