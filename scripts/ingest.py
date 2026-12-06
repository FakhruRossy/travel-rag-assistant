"""Ingest PDFs: python -m scripts.ingest [--path DIR|FILE] [--chunk-size N] [--overlap N] [--min-fill R] [--dry-run]"""
from __future__ import annotations

import argparse
import logging
import statistics
import sys
import time
from pathlib import Path

DEFAULT_DIR = Path(__file__).resolve().parents[1] / "data" / "pdfs"


def _parse() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Ingest PDFs into documents/chunks.")
    ap.add_argument("--path", type=Path, default=DEFAULT_DIR, help="PDF file or folder (default: data/pdfs)")
    ap.add_argument("--chunk-size", type=int, default=350, help="max tokens per chunk (default 350)")
    ap.add_argument("--overlap", type=int, default=50, help="overlap tokens (default 50)")
    ap.add_argument("--min-fill", type=float, default=0.85,
                    help="pack small sections until chunk >= this fraction of chunk-size (0 = one section per chunk)")
    ap.add_argument("--dry-run", action="store_true", help="load + chunk only; no embedding, no DB")
    return ap.parse_args()


def _collect(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    return sorted(p for p in path.rglob("*") if p.suffix.lower() == ".pdf")


def main() -> int:
    args = _parse()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    for noisy in ("httpx", "httpcore", "urllib3", "sentence_transformers", "pypdf"):
        logging.getLogger(noisy).setLevel(logging.ERROR)

    from app.ingest import env, gemini
    from app.ingest.chunker import chunk_pages
    from app.ingest.embedder import embed_texts, get_model, get_token_counter
    from app.ingest.loader import load_pdf
    from app.ingest.store import save_document

    if not args.path.exists():
        print(f"[GAGAL] Path tidak ditemukan: {args.path}")
        return 2
    pdfs = _collect(args.path)
    if not pdfs:
        print(f"[GAGAL] Tidak ada PDF di {args.path}")
        return 2

    t_start = time.perf_counter()
    try:
        count = get_token_counter()
        prof = env.profile()
        print(f"provider={prof.provider} model={prof.model_id} tabel={prof.chunk_table}")
        if not args.dry_run:
            if prof.provider == "gemini":
                env.gemini_api_key()
                gemini.set_patient()  # wait out the per-minute limit instead of failing
            else:
                get_model()  # fail fast on dimension mismatch before touching any PDF
    except Exception as exc:  # fatal: every PDF would fail the same way
        print(f"[GAGAL] Model/embedding tidak siap: {exc}")
        return 2

    results, skipped, failed = [], [], []
    for pdf in pdfs:
        t0 = time.perf_counter()
        try:
            pages = load_pdf(pdf)
            if not pages:
                skipped.append(pdf.name)
                print(f"[SKIP]  {pdf.name}: tidak ada teks (PDF scan?)")
                continue
            chunks = chunk_pages(pages, pdf.name, count, args.chunk_size, args.overlap, args.min_fill)
            if not chunks:
                skipped.append(pdf.name)
                print(f"[SKIP]  {pdf.name}: tidak menghasilkan chunk")
                continue
            if not args.dry_run:
                vecs = embed_texts([c.text for c in chunks])
                save_document(filename=pdf.name, doc_title=chunks[0].doc_title,
                              num_pages=len(pages), chunks=chunks, embeddings=vecs)
            toks = [c.token_count for c in chunks]
            results.append((pdf.name, len(pages), len(chunks), statistics.mean(toks), max(toks),
                            time.perf_counter() - t0))
            print(f"[OK]    {pdf.name}: {len(chunks)} chunk")
        except Exception as exc:  # one bad PDF must not stop the rest
            failed.append(pdf.name)
            print(f"[GAGAL] {pdf.name}: {type(exc).__name__}: {exc}")

    print("\n=== RINGKASAN INGEST" + (" (dry-run)" if args.dry_run else "") + " ===")
    if results:
        print(f"{'Dokumen':<34}{'Hal':>4}{'Chunk':>7}{'Rata2 tok':>11}{'Maks':>6}{'Detik':>8}")
        for name, pg, n, avg, mx, sec in results:
            print(f"{name[:33]:<34}{pg:>4}{n:>7}{avg:>11.1f}{mx:>6}{sec:>8.1f}")
        total = sum(r[2] for r in results)
        overall = sum(r[3] * r[2] for r in results) / total
        print(f"\nDokumen berhasil : {len(results)}  | Chunk total: {total}  | Rata2 token/chunk: {overall:.1f}")
    print(f"Dilewati         : {len(skipped)} {skipped or ''}")
    print(f"Gagal            : {len(failed)} {failed or ''}")
    print(f"Waktu total      : {time.perf_counter() - t_start:.1f} detik")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
