from __future__ import annotations

import asyncio

import pytest

from finance_agent.integrations.cache import RequestSpacer, TTLCache


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


class TestTTLCache:
    def test_returns_value_before_expiry(self) -> None:
        clock = FakeClock()
        cache: TTLCache[str] = TTLCache(10, clock=clock)
        cache.set("k", "v")
        clock.now += 9
        assert cache.get("k") == "v"

    def test_expires_after_ttl(self) -> None:
        clock = FakeClock()
        cache: TTLCache[str] = TTLCache(10, clock=clock)
        cache.set("k", "v")
        clock.now += 10
        assert cache.get("k") is None
        assert len(cache) == 0

    def test_evicts_least_recently_used(self) -> None:
        cache: TTLCache[int] = TTLCache(60, max_items=2)
        cache.set("a", 1)
        cache.set("b", 2)
        assert cache.get("a") == 1  # "a" becomes most recent
        cache.set("c", 3)
        assert cache.get("b") is None
        assert cache.get("a") == 1
        assert cache.get("c") == 3

    def test_zero_ttl_disables_caching(self) -> None:
        cache: TTLCache[str] = TTLCache(0)
        cache.set("k", "v")
        assert cache.get("k") is None

    def test_clear(self) -> None:
        cache: TTLCache[str] = TTLCache(60)
        cache.set("k", "v")
        cache.clear()
        assert cache.get("k") is None


class TestRequestSpacer:
    async def test_waits_for_remaining_interval(self, monkeypatch: pytest.MonkeyPatch) -> None:
        clock = FakeClock()
        sleeps: list[float] = []

        async def fake_sleep(seconds: float) -> None:
            sleeps.append(seconds)
            clock.now += seconds

        monkeypatch.setattr(asyncio, "sleep", fake_sleep)
        spacer = RequestSpacer(1.5, clock=clock)
        await spacer.wait()
        clock.now += 0.5
        await spacer.wait()
        assert sleeps == [pytest.approx(1.0)]

    async def test_no_wait_when_interval_elapsed(self, monkeypatch: pytest.MonkeyPatch) -> None:
        clock = FakeClock()
        sleeps: list[float] = []

        async def fake_sleep(seconds: float) -> None:
            sleeps.append(seconds)

        monkeypatch.setattr(asyncio, "sleep", fake_sleep)
        spacer = RequestSpacer(1.0, clock=clock)
        await spacer.wait()
        clock.now += 5
        await spacer.wait()
        assert sleeps == []

    async def test_zero_interval_is_noop(self) -> None:
        spacer = RequestSpacer(0)
        await spacer.wait()
        await spacer.wait()
