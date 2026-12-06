"""Create the tables of one embedding provider (safe to run many times).

  python -m scripts.apply_hybrid_schema                     # provider from EMBEDDING_PROVIDER
  python -m scripts.apply_hybrid_schema --provider gemini
"""
import argparse
from pathlib import Path

import psycopg

from app.ingest.env import PROVIDERS, database_url, profile


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", choices=PROVIDERS, help="override EMBEDDING_PROVIDER")
    prof = profile(ap.parse_args().provider)
    ddl = Path(__file__).with_name(prof.schema_file).read_text(encoding="utf-8")
    with psycopg.connect(database_url(), autocommit=True, prepare_threshold=None,
                         connect_timeout=15) as conn:
        with conn.transaction():
            conn.execute(ddl)
    print(f"[OK] {prof.schema_file} applied ({prof.doc_table}, {prof.chunk_table}, {prof.search_fn})")


if __name__ == "__main__":
    main()
