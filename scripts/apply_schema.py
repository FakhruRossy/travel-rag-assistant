"""Apply schema.sql to the database (safe to run repeatedly)."""
from pathlib import Path

import psycopg

from app.config import get_settings

SCHEMA = Path(__file__).resolve().parent.parent / "schema.sql"


def main() -> None:
    sql = SCHEMA.read_text(encoding="utf-8")
    with psycopg.connect(get_settings().DATABASE_URL, autocommit=True) as conn:
        conn.execute(sql)
    print("Schema applied.")


if __name__ == "__main__":
    main()
