"""IDX universe loader, sector mapping, and dual-layer FCA (Papan Pemantauan Khusus) detector."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from collections.abc import Sequence
from datetime import date
from html import unescape
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from idx_odt_radar.config import DATA_DEFAULTS_DIR
from idx_odt_radar.models import IntradayBar, StockInfo
from idx_odt_radar.providers.cache import FileCache

DEFAULT_IDX_STOCK_LIST_URL = "https://www.idx.id/en/market-data/stocks-data/stock-list"

# Captures Code, Name, and optional ListingBoard from idx.id embedded rowData.
ROW_RE = re.compile(
    r'\{[^{}]*?Code:"(?P<code>[A-Z0-9]{4,5})"[^{}]*?Name:"(?P<name>.*?)"'
    r'(?:[^{}]*?ListingBoard:"(?P<board>.*?)")?[^{}]*?\}',
    re.DOTALL,
)

# IDX Periodic Call Auction matching windows (WIB): ~09:55, 10:55, 11:55, 14:55, 15:55
_FCA_BOARD_MARKERS = ("pemantauan khusus", "watchlist", "fca")


def load_sector_map(data_dir: Path | None = None) -> dict[str, str]:
    """Return mapping of symbol -> sector key (e.g. ANTM -> GOLD_METALS)."""
    symbol_to_sector: dict[str, str] = {}
    candidates = [DATA_DEFAULTS_DIR / "idx_sectors.json"]
    if data_dir is not None:
        candidates.append(data_dir / "idx_sectors.json")
    for path in candidates:
        if path.exists():
            payload = json.loads(path.read_text(encoding="utf-8"))
            for sector, symbols in payload.items():
                for sym in symbols:
                    symbol_to_sector[str(sym).strip().upper()] = str(sector).strip().upper()
    return symbol_to_sector


def load_fca_exclusions(data_dir: Path | None = None) -> frozenset[str]:
    excluded: set[str] = set()
    candidates = [DATA_DEFAULTS_DIR / "fca_exclusions.json"]
    if data_dir is not None:
        candidates.append(data_dir / "fca_exclusions.json")
    for path in candidates:
        if path.exists():
            payload = json.loads(path.read_text(encoding="utf-8"))
            for sym in payload.get("symbols", []):
                cleaned = str(sym).strip().upper()
                if cleaned:
                    excluded.add(cleaned)
    return frozenset(excluded)


def _clean_text(value: str | None) -> str:
    if not value:
        return ""
    return unescape(value.replace(r"\/", "/").replace(r"\"", '"')).strip()


def is_fca_board(board: str) -> bool:
    lowered = board.lower().strip()
    return any(marker in lowered for marker in _FCA_BOARD_MARKERS)


def detect_fca_by_intraday_pattern(bars_5m: Sequence[IntradayBar]) -> tuple[bool, str]:
    """Detect Periodic Call Auction (FCA) behavior from 5-minute intraday bars.

    Regular-board liquid IDX stocks (>= Rp 5B/day) print dozens of continuous 5m bars
    across 09:00-15:50 WIB. FCA stocks only match trades in discrete hourly call-auction
    windows (at most ~5 matching slots/day, concentrated around minute :50-:59 or :00).
    """
    if not bars_5m:
        return False, ""

    by_day: dict[date, list[IntradayBar]] = defaultdict(list)
    for bar in bars_5m:
        if bar.volume > 0:
            by_day[bar.timestamp.date()].append(bar)

    active_days = [bars for bars in by_day.values() if bars]
    if len(active_days) < 2:
        return False, ""

    bars_per_day = [len(bars) for bars in active_days]
    avg_bars = sum(bars_per_day) / len(bars_per_day)
    max_bars = max(bars_per_day)

    all_active = [bar for bars in active_days for bar in bars]
    auction_slot_hits = sum(
        1 for bar in all_active if bar.timestamp.minute in (50, 55, 0)
    )
    auction_share = auction_slot_hits / max(1, len(all_active))

    if max_bars <= 7 and avg_bars <= 6.0 and auction_share >= 0.75:
        return (
            True,
            f"periodic call-auction 5m signature ({avg_bars:.1f} bars/day, {auction_share:.0%} auction slots)",
        )
    return False, ""


def parse_idx_stock_list_html(
    page_html: str,
    sector_map: dict[str, str],
    manual_fca: frozenset[str],
) -> list[StockInfo]:
    seen: set[str] = set()
    stocks: list[StockInfo] = []
    for match in ROW_RE.finditer(page_html):
        code = match.group("code").strip().upper()
        if not code or len(code) != 4 or code in seen:
            continue
        seen.add(code)
        name = _clean_text(match.group("name")) or code
        board = _clean_text(match.group("board")) or "UNKNOWN"
        fca = code in manual_fca or is_fca_board(board)
        stocks.append(
            StockInfo(
                symbol=code,
                name=name,
                sector=sector_map.get(code, "OTHER"),
                board=board,
                is_fca=fca,
            )
        )
    return stocks


class IdxUniverseProvider:
    def __init__(
        self,
        cache: FileCache,
        *,
        data_dir: Path | None = None,
        url: str = DEFAULT_IDX_STOCK_LIST_URL,
        timeout_seconds: int = 25,
        cache_max_age_seconds: float = 12 * 60 * 60,
    ) -> None:
        self.cache = cache
        self.data_dir = data_dir
        self.url = url
        self.timeout_seconds = timeout_seconds
        self.cache_max_age_seconds = cache_max_age_seconds

    def fetch_universe(self, *, prioritize_known_liquid: bool = True) -> list[StockInfo]:
        sector_map = load_sector_map(self.data_dir)
        manual_fca = load_fca_exclusions(self.data_dir)

        raw_html = self.cache.read_text(
            "idx-universe", "stock-list", max_age_seconds=self.cache_max_age_seconds
        )
        if raw_html is None:
            try:
                request = Request(
                    self.url,
                    headers={
                        "User-Agent": "Mozilla/5.0 idx-odt-radar/0.1",
                        "Accept": "text/html,application/xhtml+xml",
                    },
                )
                with urlopen(request, timeout=self.timeout_seconds) as response:
                    raw_html = response.read().decode("utf-8", errors="replace")
                if ROW_RE.search(raw_html):
                    self.cache.write_text("idx-universe", "stock-list", raw_html)
                else:
                    raw_html = None
            except (HTTPError, URLError, TimeoutError, OSError):
                raw_html = self.cache.read_text("idx-universe", "stock-list")

        stocks: list[StockInfo] = []
        if raw_html:
            stocks = parse_idx_stock_list_html(raw_html, sector_map, manual_fca)

        if not stocks:
            # Offline/fallback high-beta liquid IDX universe from curated sector map
            stocks = [
                StockInfo(
                    symbol=sym,
                    name=sym,
                    sector=sector,
                    board="REGULAR_FALLBACK",
                    is_fca=sym in manual_fca,
                )
                for sym, sector in sorted(sector_map.items())
            ]

        if prioritize_known_liquid:
            # Put mapped active/sector stocks first so capped scans hit high-liquidity names first
            stocks.sort(key=lambda s: (0 if s.symbol in sector_map else 1, s.symbol))

        return stocks
