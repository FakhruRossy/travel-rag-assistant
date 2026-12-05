"""Try the RAG pipeline without HTTP.

Usage: docker compose exec api python -m scripts.ask "pertanyaan" [--debug]
"""
import argparse

from app import db
from app.config import get_settings
from app.rag import pipeline, retriever
from app.rag.errors import LLMQuotaError, LLMUnavailableError, RetrievalDBError


def main() -> int:
    ap = argparse.ArgumentParser(description="Ask the travel assistant from the CLI")
    ap.add_argument("question")
    ap.add_argument("--debug", action="store_true", help="show raw retrieval incl. below threshold")
    args = ap.parse_args()

    db.init_pool()
    try:
        if args.debug:
            cfg = get_settings()
            print(f"min_similarity={cfg.RETRIEVAL_MIN_SIMILARITY} top_k={cfg.RETRIEVAL_TOP_K}")
            for c in retriever.search(args.question):
                flag = "ok  " if c.similarity >= cfg.RETRIEVAL_MIN_SIMILARITY else "DROP"
                print(f"  [{flag}] {c.similarity:.3f} {c.filename} p.{c.page} | {c.section}")
        try:
            res = pipeline.ask(args.question, use_cache=False)
        except RetrievalDBError as exc:
            print(f"[DB ERROR] {exc}")
            return 2
        except (LLMQuotaError, LLMUnavailableError) as exc:
            print(f"[LLM ERROR] {type(exc).__name__}: {exc}")
            return 3
        print(f"\n{res.answer}\n")
        print(f"model : {res.model}  tokens: {res.total_tokens}")
        for s in res.sources:
            print(f"source: {s.filename} p.{s.page} ({s.similarity})")
        return 0
    finally:
        db.close_pool()


if __name__ == "__main__":
    raise SystemExit(main())
