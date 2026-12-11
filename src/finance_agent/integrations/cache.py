"""Small async-friendly primitives: a TTL cache and a request-spacing limiter."""

from __future__ import annotations

import asyncio
import time
from collections import OrderedDict
from collections.abc import Callable
from typing import Generic, TypeVar

ValueT = TypeVar("ValueT")


class TTLCache(Generic[ValueT]):
    """A bounded in-memory cache whose entries expire after ``ttl_seconds``.

    Least-recently-used entries are evicted once ``max_items`` is reached.
    A TTL of ``0`` disables caching entirely.
    """

    def __init__(
        self,
        ttl_seconds: float,
        *,
        max_items: int = 1024,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._ttl = ttl_seconds
        self._max_items = max_items
        self._clock = clock
        self._entries: OrderedDict[str, tuple[float, ValueT]] = OrderedDict()

    def get(self, key: str) -> ValueT | None:
        if self._ttl <= 0:
            return None
        entry = self._entries.get(key)
        if entry is None:
            return None
        expires_at, value = entry
        if self._clock() >= expires_at:
            del self._entries[key]
            return None
        self._entries.move_to_end(key)
        return value

    def set(self, key: str, value: ValueT) -> None:
        if self._ttl <= 0:
            return
        self._entries[key] = (self._clock() + self._ttl, value)
        self._entries.move_to_end(key)
        while len(self._entries) > self._max_items:
            self._entries.popitem(last=False)

    def clear(self) -> None:
        self._entries.clear()

    def __len__(self) -> int:
        return len(self._entries)


class RequestSpacer:
    """Guarantee a minimum interval between consecutive calls.

    Alpha Vantage's free tier throttles bursts, so instead of failing and
    retrying we simply space requests out. Concurrent callers queue on a lock.
    """

    def __init__(
        self,
        min_interval_seconds: float,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._interval = min_interval_seconds
        self._clock = clock
        self._lock = asyncio.Lock()
        self._last_call: float | None = None

    async def wait(self) -> None:
        if self._interval <= 0:
            return
        async with self._lock:
            now = self._clock()
            if self._last_call is not None:
                remaining = self._interval - (now - self._last_call)
                if remaining > 0:
                    await asyncio.sleep(remaining)
            self._last_call = self._clock()
