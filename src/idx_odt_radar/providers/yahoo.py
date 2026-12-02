"""Yahoo Finance v8 chart provider for daily (1d) and 5-minute intraday (5m) bars."""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from idx_odt_radar.market.calendar import WIB
from idx_odt_radar.models import DailyBar, IntradayBar
from idx_odt_radar.providers.cache import FileCache


class YahooChartProvider:
    def __init__(
        self,
        cache: FileCache,
        *,
        max_workers: int = 10,
        timeout_seconds: int = 15,
        daily_cache_ttl: float = 2 * 60 * 60,
        intraday_cache_ttl: float = 15 * 60,
    ) -> None:
        self.cache = cache
        self.max_workers = max_workers
        self.timeout_seconds = timeout_seconds
        self.daily_cache_ttl = daily_cache_ttl
        self.intraday_cache_ttl = intraday_cache_ttl

    def fetch_daily(
        self,
        symbol_to_ticker: dict[str, str],
        *,
        range_value: str = "1y",
        cutoff_before_date: date | None = None,
        force_refresh: bool = False,
    ) -> dict[str, list[DailyBar]]:
        ttl = 0.0 if force_refresh else self.daily_cache_ttl
        results: dict[str, list[DailyBar]] = {}

        def _worker(symbol: str, ticker: str) -> list[DailyBar]:
            raw = self._fetch_raw(ticker, interval="1d", range_value=range_value, ttl=ttl)
            if raw is None:
                return []
            bars = parse_daily_payload(symbol, raw)
            if cutoff_before_date is not None:
                bars = [b for b in bars if b.date < cutoff_before_date]
            return bars

        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            futs = {
                pool.submit(_worker, sym, tkr): sym
                for sym, tkr in symbol_to_ticker.items()
            }
            for fut in as_completed(futs):
                sym = futs[fut]
                try:
                    results[sym] = fut.result()
                except Exception:
                    results[sym] = []
        return results

    def fetch_intraday_5m(
        self,
        symbol_to_ticker: dict[str, str],
        *,
        range_value: str = "5d",
        force_refresh: bool = False,
    ) -> dict[str, list[IntradayBar]]:
        ttl = 0.0 if force_refresh else self.intraday_cache_ttl
        results: dict[str, list[IntradayBar]] = {}

        def _worker(symbol: str, ticker: str) -> list[IntradayBar]:
            raw = self._fetch_raw(ticker, interval="5m", range_value=range_value, ttl=ttl)
            if raw is None:
                return []
            return parse_intraday_payload(symbol, raw)

        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            futs = {
                pool.submit(_worker, sym, tkr): sym
                for sym, tkr in symbol_to_ticker.items()
            }
            for fut in as_completed(futs):
                sym = futs[fut]
                try:
                    results[sym] = fut.result()
                except Exception:
                    results[sym] = []
        return results

    def _fetch_raw(
        self,
        ticker: str,
        *,
        interval: str,
        range_value: str,
        ttl: float,
    ) -> str | None:
        cache_key = f"{ticker}_{interval}_{range_value}"
        if ttl > 0:
            cached = self.cache.read_text("yahoo", cache_key, max_age_seconds=ttl)
            if cached is not None:
                return cached

        url = (
            f"https://query2.finance.yahoo.com/v8/finance/chart/{ticker}"
            f"?range={range_value}&interval={interval}&includePrePost=false"
        )
        req = Request(
            url,
            headers={
                "User-Agent": "Mozilla/5.0 idx-odt-radar/0.1",
                "Accept": "application/json",
            },
        )
        try:
            with urlopen(req, timeout=self.timeout_seconds) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
            if raw and '"result":[' in raw:
                self.cache.write_text("yahoo", cache_key, raw)
                return raw
        except (HTTPError, URLError, TimeoutError, OSError):
            pass

        # Fallback to stale cache if live network failed
        return self.cache.read_text("yahoo", cache_key)


def _list_val(values: Sequence[float | int | None] | None, idx: int):
    if values is None or idx >= len(values):
        return None
    return values[idx]


def parse_daily_payload(symbol: str, raw_payload: str) -> list[DailyBar]:
    try:
        data = json.loads(raw_payload)
    except json.JSONDecodeError:
        return []
    chart = data.get("chart") or {}
    if chart.get("error"):
        return []
    results = chart.get("result") or []
    if not results:
        return []
    res = results[0]
    timestamps = res.get("timestamp") or []
    quotes = (res.get("indicators") or {}).get("quote") or []
    if not timestamps or not quotes:
        return []
    quote = quotes[0]

    by_date: dict[date, DailyBar] = {}
    for idx, ts in enumerate(timestamps):
        o = _list_val(quote.get("open"), idx)
        h = _list_val(quote.get("high"), idx)
        lo = _list_val(quote.get("low"), idx)
        c = _list_val(quote.get("close"), idx)
        v = _list_val(quote.get("volume"), idx)
        if None in (o, h, lo, c):
            continue
        if float(o) <= 0 or float(c) <= 0 or float(h) < float(lo):
            continue
        bar_date = datetime.fromtimestamp(int(ts), tz=WIB).date()
        by_date[bar_date] = DailyBar(
            symbol=symbol,
            date=bar_date,
            open=float(o),
            high=float(h),
            low=float(lo),
            close=float(c),
            volume=max(0, int(v or 0)),
        )
    return sorted(by_date.values(), key=lambda b: b.date)


def parse_intraday_payload(symbol: str, raw_payload: str) -> list[IntradayBar]:
    try:
        data = json.loads(raw_payload)
    except json.JSONDecodeError:
        return []
    chart = data.get("chart") or {}
    if chart.get("error"):
        return []
    results = chart.get("result") or []
    if not results:
        return []
    res = results[0]
    timestamps = res.get("timestamp") or []
    quotes = (res.get("indicators") or {}).get("quote") or []
    if not timestamps or not quotes:
        return []
    quote = quotes[0]

    bars: list[IntradayBar] = []
    seen_ts: set[int] = set()
    for idx, ts in enumerate(timestamps):
        ts_int = int(ts)
        if ts_int in seen_ts:
            continue
        seen_ts.add(ts_int)
        o = _list_val(quote.get("open"), idx)
        h = _list_val(quote.get("high"), idx)
        lo = _list_val(quote.get("low"), idx)
        c = _list_val(quote.get("close"), idx)
        v = _list_val(quote.get("volume"), idx)
        if None in (o, h, lo, c):
            continue
        if float(o) <= 0 or float(c) <= 0:
            continue
        bars.append(
            IntradayBar(
                symbol=symbol,
                timestamp=datetime.fromtimestamp(ts_int, tz=WIB),
                open=float(o),
                high=float(h),
                low=float(lo),
                close=float(c),
                volume=max(0, int(v or 0)),
            )
        )
    bars.sort(key=lambda b: b.timestamp)
    return bars
