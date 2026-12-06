"""Why does a question without a package name fail? No LLM calls.

  python -m scripts.diagnose "Kapan paling lambat pelunasan?"
"""
from __future__ import annotations

import argparse
import re

from app.ingest.env import PROVIDERS
from scripts.eval_retrieval import use_provider


def main() -> None:
    from app import db
    from app.config import get_settings
    from app.rag import ambiguity, prompt, query, retriever

    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--provider", choices=PROVIDERS)
    args = ap.parse_args()
    provider = use_provider(args.provider)
    cfg = get_settings()
    db.init_pool()
    try:
        ranked, pool, docs = retriever._search(args.question, None, None)
    finally:
        db.close_pool()

    top = max((c.similarity for c in ranked), default=0.0)
    blocked = top < cfg.min_similarity
    print(f"provider={provider} ambang={cfg.min_similarity} skor_top={top:.3f} -> {'DIBLOKIR' if blocked else 'lolos'}")
    print(f"tsquery: {query.build_tsquery(args.question)}")
    topic = ambiguity.detect_topic(args.question)
    if topic is None:
        print("Tidak ada topik yang dikenali app/rag/ambiguity.py.")
        return
    sent = {c.chunk_id for c in prompt.pack_context(retriever.gate(ranked, args.question),
                                                    cfg.CONTEXT_TOKEN_BUDGET)[1]}
    hits = [c for c in pool if re.search(topic.content, c.content, re.I | re.S)]
    print(f"\nChunk yang memuat topik '{topic.label}' (jalur LAMA):")
    for c in hits:
        position = next((i for i, r in enumerate(ranked, 1) if r.chunk_id == c.chunk_id), None)
        where = "dikirim ke LLM" if c.chunk_id in sent else "TIDAK dikirim"
        print(f"  {c.filename} p.{c.page} cos={c.similarity:.3f} peringkat={position or 'di luar top-k'} -> {where}")
    missing = sorted({c.filename for c in hits if c.chunk_id not in sent} - {c.filename for c in hits if c.chunk_id in sent})
    print("\nKesimpulan:")
    if not hits:
        print("  Tidak ada chunk yang memuat topik ini. Periksa ingest atau kata yang dipakai PDF.")
    elif blocked:
        print("  PENYEBAB: ambang memblokir pertanyaan sebelum sampai ke LLM.")
    elif missing:
        print(f"  PENYEBAB: ranking tidak membawa aturan dari: {', '.join(missing)}")
    else:
        print("  Semua dokumen terkait sudah sampai ke LLM: penyebabnya di prompt/LLM.")


if __name__ == "__main__":
    main()
