"""NEW ambiguous questions written in Room 4b to test the ambiguity fix.

Not blind: written by the author of the fix, in the same session. Report separately from
scripts/eval_holdout.py.

  python -m scripts.eval_ambiguous                      # retrieval only
  python -m scripts.eval_ambiguous --answers --fix off  # before
  python -m scripts.eval_ambiguous --answers --fix on   # after
"""
from __future__ import annotations

import argparse
import os
import time

from app.ingest.env import PROVIDERS
from scripts.eval_holdout import handles_ambiguity
from scripts.eval_retrieval import use_provider

# (group, question). "topik" = covered by a topic in app/rag/ambiguity.py,
# "luar" = not covered (shows how far the fix generalizes),
# "umum" = a general FAQ rule is also a fine answer (judge by hand),
# "tolak" = unknown trip, must still be refused.
CASES = [
    ("topik", "Pelunasan harus beres H berapa sebelum berangkat?"),
    ("topik", "Sisa pembayaran paling telat dilunasi kapan ya?"),
    ("topik", "Harga untuk anak 8 tahun berapa?"),
    ("topik", "Hotelnya bintang berapa?"),
    ("umum", "DP-nya berapa ya?"),
    ("umum", "Kalau saya batal seminggu sebelum berangkat, kena potongan berapa?"),
    ("luar", "Hari ke-2 ngapain aja?"),
    ("topik", "Sudah termasuk makan belum?"),
    ("tolak", "Kapan pelunasan paket umroh?"),
    ("tolak", "Berapa DP untuk tur ke Korea?"),
]


def main() -> None:
    from app import db
    from app.config import get_settings
    from app.rag import pipeline, retriever
    from app.rag.errors import (
        EmbeddingQuotaError, EmbeddingUnavailableError, LLMQuotaError, LLMUnavailableError,
    )

    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", action="store_true", help="call the LLM too")
    ap.add_argument("--delay", type=float, default=30.0)
    ap.add_argument("--provider", choices=PROVIDERS)
    ap.add_argument("--fix", choices=("on", "off"))
    args = ap.parse_args()
    if args.fix:
        os.environ["AMBIGUITY_FIX"] = "true" if args.fix == "on" else "false"
        get_settings.cache_clear()
    provider = use_provider(args.provider)
    cfg = get_settings()
    print(f"provider={provider} ambang={cfg.min_similarity} perbaikan_ambigu={'on' if cfg.AMBIGUITY_FIX else 'off'}")
    score: dict[str, list[bool]] = {}
    db.init_pool()
    try:
        for i, (group, question) in enumerate(CASES, 1):
            try:
                if not args.answers:
                    chunks = retriever.retrieve(question)
                    state = "DIBLOKIR" if not chunks else "perbaikan aktif" if chunks[0].clarify else "jalur biasa"
                    docs = sorted({c.filename for c in chunks if c.filename})
                    print(f"{i:>2}. {group:<5} {state:<15} | {question}\n      dokumen di konteks: {docs}")
                    continue
                res = pipeline.ask(question, use_cache=False)
            except (LLMQuotaError, LLMUnavailableError, EmbeddingQuotaError, EmbeddingUnavailableError) as exc:
                print(f"\n{i}. [ERROR {type(exc).__name__}] {question}")
                time.sleep(args.delay)
                continue
            if group == "tolak":
                mark = "OK" if not res.sources else "CEK"
            elif group == "umum":
                mark = "MANUAL"
            else:
                mark = "OK" if handles_ambiguity(res.answer) else "CEK"
            if mark != "MANUAL":
                score.setdefault(group, []).append(mark == "OK")
            print(f"\n{i}. [otomatis {mark}] ({group}) {question}\n{res.answer}")
            if res.model:
                time.sleep(args.delay)
    finally:
        db.close_pool()
    for group, results in score.items():
        print(f"{group}: {sum(results)}/{len(results)} OK (otomatis)")


if __name__ == "__main__":
    main()
