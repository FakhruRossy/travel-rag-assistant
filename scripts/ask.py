"""Try the RAG pipeline without HTTP.

Usage: docker compose exec api python -m scripts.ask "pertanyaan" [--debug]
"""
import argparse

from app import db
from app.config import get_settings
from app.rag import pipeline, prompt, retriever
from app.rag.errors import (
    EmbeddingQuotaError, EmbeddingUnavailableError, LLMQuotaError, LLMUnavailableError, RetrievalDBError,
)


def debug_lines(question: str, chunks: list) -> list[str]:
    """CTX = sent to the LLM, CUT = over the token budget, GATE = whole question blocked.

    The threshold applies to the best score of the question, not to each chunk.
    """
    cfg = get_settings()
    passed = retriever.gate(chunks, question)
    used = {c.chunk_id for c in prompt.pack_context(passed, cfg.CONTEXT_TOKEN_BUDGET)[1]}
    lines = [f"min_similarity={cfg.min_similarity} provider={cfg.provider} top_k={cfg.RETRIEVAL_TOP_K} "
             f"budget={cfg.CONTEXT_TOKEN_BUDGET}"]
    for c in chunks:
        flag = "GATE" if not passed else "CTX " if c.chunk_id in used else "CUT "
        low = " (cos < ambang)" if c.similarity < cfg.min_similarity else ""
        lines.append(f"  [{flag}] {c.similarity:.3f} {c.filename} p.{c.page} | {c.section}{low}")
    return lines


def main() -> int:
    ap = argparse.ArgumentParser(description="Ask the travel assistant from the CLI")
    ap.add_argument("question")
    ap.add_argument("--debug", action="store_true", help="show raw retrieval incl. below threshold")
    args = ap.parse_args()

    db.init_pool()
    try:
        if args.debug:
            print("\n".join(debug_lines(args.question, retriever.search(args.question))))
            final = retriever.retrieve(args.question)
            if final and final[0].clarify:
                files = ", ".join(f"{c.filename} p.{c.page}" for c in final)
                print(f"  [AMBIGU] konteks diganti perbaikan ambiguitas: {files}")
        try:
            res = pipeline.ask(args.question, use_cache=False)
        except RetrievalDBError as exc:
            print(f"[DB ERROR] {exc}")
            return 2
        except (EmbeddingQuotaError, EmbeddingUnavailableError) as exc:
            print(f"[EMBEDDING ERROR] {type(exc).__name__}: {exc}")
            return 3
        except (LLMQuotaError, LLMUnavailableError) as exc:
            print(f"[LLM ERROR] {type(exc).__name__}: {exc}")
            return 3
        print(f"\n{res.answer}\n")
        print(f"model : {res.model}  tokens: {res.total_tokens}")
        for s in res.sources:
            print(f"source: {s.filename} p.{s.page} ({s.similarity})")
        if not res.sources:
            print("source: (tidak ada)")
        return 0
    finally:
        db.close_pool()


if __name__ == "__main__":
    raise SystemExit(main())
