"""Sliding-window rate limits: per client IP per minute, and global per day (in-memory)."""
import threading
import time
from collections import deque

from fastapi import HTTPException, Request

from app.config import get_settings

WINDOW_SECONDS = 60
DAY_SECONDS = 86_400
MAX_TRACKED_IPS = 10_000


class SlidingWindowLimiter:
    def __init__(self, window_seconds: int = WINDOW_SECONDS):
        self.window = window_seconds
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
            while q and q[0] <= now - self.window:
                q.popleft()
            if len(q) >= limit:
                return max(1.0, q[0] + self.window - now)
            q.append(now)
            return 0.0

    def _prune(self, now: float) -> None:
        for k in [k for k, q in self._hits.items() if not q or q[-1] <= now - self.window]:
            del self._hits[k]


limiter = SlidingWindowLimiter()
daily_limiter = SlidingWindowLimiter(DAY_SECONDS)


def client_ip(request: Request) -> str:
    """Behind a proxy, only trust what the platform itself writes (clients can forge headers)."""
    cfg = get_settings()
    header = cfg.CLIENT_IP_HEADER.strip()
    if header:
        value = request.headers.get(header, "").split(",")[0].strip()
        if value:
            return value
    if cfg.TRUSTED_PROXY_HOPS > 0:
        raw = ",".join(request.headers.getlist("x-forwarded-for"))
        hops = [h.strip() for h in raw.split(",") if h.strip()]
        if len(hops) >= cfg.TRUSTED_PROXY_HOPS:
            return hops[-cfg.TRUSTED_PROXY_HOPS]
    return request.client.host if request.client else "unknown"


def _reject(wait: float, detail: str) -> None:
    raise HTTPException(status_code=429, detail=detail, headers={"Retry-After": str(int(wait) + 1)})


def rate_limit(request: Request) -> None:
    """FastAPI dependency. A request blocked per IP does not use up the daily quota."""
    cfg = get_settings()
    wait = limiter.check(client_ip(request), cfg.RATE_LIMIT_PER_MINUTE)
    if wait > 0:
        _reject(wait, "Terlalu banyak permintaan. Coba lagi sebentar lagi.")
    wait = daily_limiter.check("all", cfg.RATE_LIMIT_PER_DAY)
    if wait > 0:
        _reject(wait, "Kuota harian demo sudah habis. Coba lagi besok.")
