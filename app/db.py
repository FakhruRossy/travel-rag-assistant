"""Simple psycopg v3 connection pool and DB health check."""
from psycopg_pool import ConnectionPool

from app.config import get_settings

_pool: ConnectionPool | None = None


def init_pool() -> ConnectionPool:
    """Create the pool once; open without blocking so the app can boot if DB is down."""
    global _pool
    if _pool is None:
        _pool = ConnectionPool(
            conninfo=get_settings().DATABASE_URL,
            min_size=1,
            max_size=4,
            # Avoid prepared statements behind the pooler
            kwargs={"prepare_threshold": None},
            open=False,
        )
        _pool.open(wait=False)
    return _pool


def get_pool() -> ConnectionPool:
    return _pool if _pool is not None else init_pool()


def close_pool() -> None:
    global _pool
    if _pool is not None:
        _pool.close()
        _pool = None


def check_db() -> dict:
    """Return DB status; never raises."""
    try:
        with get_pool().connection(timeout=5) as conn:
            conn.execute("SELECT 1")
            row = conn.execute(
                "SELECT 1 FROM pg_extension WHERE extname = 'vector'"
            ).fetchone()
        return {"connected": True, "pgvector": row is not None}
    except Exception as exc:  # noqa: BLE001
        return {"connected": False, "pgvector": False, "error": type(exc).__name__}
