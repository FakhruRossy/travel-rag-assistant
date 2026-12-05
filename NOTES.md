# Technical Notes
- Backend: FastAPI on Python 3.12 (Docker); host Python 3.14 is not used.
- DB: Supabase Postgres + pgvector via psycopg v3 (simple pool).
- Connection: Supabase Session pooler URL (not direct connection).
- Tables: documents, chunks; chunks.embedding is vector(384) with HNSW cosine index.
- Search: SQL function match_chunks(query_embedding, match_count).
- Embedding: local sentence-transformers paraphrase-multilingual-MiniLM-L12-v2 (384 dims).
- Torch CPU-only wheel to keep the image small (WSL limited to 4GB RAM).
- LLM: Groq via OpenAI-compatible API (https://api.groq.com/openai/v1).
- Models: openai/gpt-oss-120b -> openai/gpt-oss-20b -> qwen/qwen3.8-27b (fallback order).
- Groq free limits: 30 RPM, 8K tokens/min, 200K tokens/day per model.
- Config via pydantic-settings from .env; secrets never committed.
- HuggingFace model cache lives in a Docker volume (no re-download).
- Setup only: no ingest, retrieval, or chat logic yet.

## Room 3 decisions
- Retrieval: top-k 4, similarity >= 0.30 (RETRIEVAL_MIN_SIMILARITY); empty result skips the LLM.
- Prompt: strict Indonesian system prompt; question wrapped as data against prompt injection.
- Context budget ~2000 est. tokens (chars/3); lowest-similarity chunks dropped first.
- LLM: 1 retry (0.6s backoff) per model, then next model; long Retry-After on 429 skips the retry.
- reasoning_effort goes only to openai/gpt-oss models; dropped automatically on HTTP 400.
- Cache: in-memory LRU + TTL (1h, 200 items); key = lowercased, whitespace-collapsed question.
- Rate limit: 10 req/min/IP sliding window; in-memory, per process (use --proxy-headers behind a proxy).
