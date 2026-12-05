"""Apply scripts/schema_hybrid.sql (safe to run many times). Usage: python -m scripts.apply_hybrid_schema"""
from pathlib import Path

import psycopg

from app.ingest.env import database_url


def main() -> None:
    ddl = Path(__file__).with_name("schema_hybrid.sql").read_text(encoding="utf-8")
    with psycopg.connect(database_url(), autocommit=True, prepare_threshold=None,
                         connect_timeout=15) as conn:
        with conn.transaction():
            conn.execute(ddl)
    print("[OK] schema_hybrid.sql applied (documents_v2, chunks_v2, search_chunks_v2)")


if __name__ == "__main__":
    main()
