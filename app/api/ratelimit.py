"""Simple sliding-window rate limit per client IP (in-memory)."""
import threading
import time
from collections import deque

from fastapi import HTTPException, Request

from app.config import get_settings

WINDOW_SECONDS = 60
MAX_TRACKED_IPS = 10_000


class SlidingWindowLimiter:
    def __init__(self):
        self._hits: dict[str, deque] = {}
        self._lock = threading.Lock()

    def check(self, key: str, limit: int) -> float:
        """Record a hit. Returns 0 if allowed, else seconds until a slot frees up."""
        if limit <= 0:
            return 0.0
        now = time.monotonic()
        with self._lock:
            if len(self._hits) > MAX_TRACKED_IPS:
                self._prune(now)
            q = self._hits.setdefault(key, deque())
            while q and q[0] <= now - WINDOW_SECONDS:
                q.popleft()
            if len(q) >= limit:
                return max(1.0, q[0] + WINDOW_SECONDS - now)
            q.append(now)
            return 0.0

    def _prune(self, now: float) -> None:
        for k in [k for k, q in self._hits.items() if not q or q[-1] <= now - WINDOW_SECONDS]:
            del self._hits[k]


limiter = SlidingWindowLimiter()


def rate_limit(request: Request) -> None:
    """FastAPI dependency. Behind a proxy, run uvicorn with --proxy-headers."""
    ip = request.client.host if request.client else "unknown"
    wait = limiter.check(ip, get_settings().RATE_LIMIT_PER_MINUTE)
    if wait > 0:
        raise HTTPException(
            status_code=429,
            detail="Terlalu banyak permintaan. Coba lagi sebentar lagi.",
            headers={"Retry-After": str(int(wait) + 1)},
        )
