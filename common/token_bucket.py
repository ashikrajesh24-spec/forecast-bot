"""Rate limiter for services that allow a fixed number of calls per minute."""

from __future__ import annotations

import asyncio
import time


class TokenBucket:
    """Async-safe token bucket rate limiter: *rate* calls per second, *burst* at once."""

    def __init__(self, rate: float, burst: int) -> None:
        self._rate = rate
        self._burst = burst
        self._tokens = float(burst)
        self._last_refill = time.monotonic()
        self._lock = asyncio.Lock()

    async def acquire(self) -> None:
        """Wait until a token is available, then consume it."""
        async with self._lock:
            now = time.monotonic()
            self._tokens = min(
                float(self._burst),
                self._tokens + (now - self._last_refill) * self._rate,
            )
            self._last_refill = now
            if self._tokens < 1:
                deficit = 1 - self._tokens
                self._tokens = 0.0
                self._last_refill = now + deficit / self._rate
            else:
                deficit = 0.0
                self._tokens -= 1.0
        if deficit > 0:
            await asyncio.sleep(deficit / self._rate)
