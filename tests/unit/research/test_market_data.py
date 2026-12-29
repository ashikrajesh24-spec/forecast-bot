"""The price files: one download each, however many questions ask."""

from __future__ import annotations

import asyncio

from research.market_data import MarketData


async def test_questions_share_one_download(tmp_path, monkeypatch):
    asked: list[tuple[str, int]] = []

    async def fake_fetch(self, symbol, years):
        asked.append((symbol, years))
        await asyncio.sleep(0)
        return [["2026-12-28", 1.0, 2.0, 0.5, float(years)]]

    monkeypatch.setattr(MarketData, "_fetch_yahoo", fake_fetch)
    clients = [MarketData(cache_dir=tmp_path) for _ in range(6)]
    await asyncio.gather(*[md.yahoo_daily("^VXN") for md in clients])
    five_years = await clients[0].yahoo_daily("^VXN", years=5)
    for md in clients:
        await md.close()
    assert asked == [("^VXN", 15), ("^VXN", 5)]
    assert five_years[0].close == 5.0
