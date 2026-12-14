"""In-memory sliding-window-log rate limiter, keyed by client IP.

Each key keeps a deque of request timestamps; a request is allowed when fewer
than `limit` timestamps fall inside the trailing `window` seconds. Unlike a
fixed window, this never admits a 2x burst across a minute boundary.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Callable

from fastapi import HTTPException, Request

MAX_TRACKED_KEYS = 10_000


class SlidingWindowRateLimiter:
    def __init__(self, limit: int, window_s: float = 60.0, clock: Callable[[], float] = time.monotonic):
        if limit < 1 or window_s <= 0:
            raise ValueError("limit must be >= 1 and window must be > 0")
        self.limit = limit
        self.window_s = window_s
        self._clock = clock
        self._hits: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def check(self, key: str) -> tuple[bool, float]:
        """Record a hit for `key`. Returns `(allowed, retry_after_seconds)`."""
        now = self._clock()
        cutoff = now - self.window_s
        with self._lock:
            hits = self._hits.get(key)
            if hits is None:
                if len(self._hits) >= MAX_TRACKED_KEYS:
                    self._evict_idle(cutoff)
                hits = self._hits[key] = deque()
            while hits and hits[0] <= cutoff:
                hits.popleft()
            if len(hits) >= self.limit:
                return False, max(0.0, hits[0] + self.window_s - now)
            hits.append(now)
            return True, 0.0

    def _evict_idle(self, cutoff: float) -> None:
        for k in [k for k, h in self._hits.items() if not h or h[-1] <= cutoff]:
            del self._hits[k]

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()


def client_ip(request: Request) -> str:
    # uvicorn --proxy-headers rewrites request.client from X-Forwarded-For when
    # the proxy is trusted, so we never parse the header ourselves (spoofable).
    return request.client.host if request.client else "unknown"


def rate_limited(limiter_name: str) -> Callable[[Request], None]:
    """FastAPI dependency enforcing `request.app.state.<limiter_name>`."""

    def dependency(request: Request) -> None:
        limiter: SlidingWindowRateLimiter = getattr(request.app.state, limiter_name)
        allowed, retry_after = limiter.check(client_ip(request))
        if not allowed:
            raise HTTPException(
                status_code=429,
                detail=f"rate limit exceeded: {limiter.limit} requests per {int(limiter.window_s)}s",
                headers={"Retry-After": str(max(1, round(retry_after + 0.5)))},
            )

    return dependency
