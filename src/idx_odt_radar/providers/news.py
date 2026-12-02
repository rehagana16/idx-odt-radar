"""Indonesian market RSS news fetcher, ticker matcher, and catalyst/trap classifier."""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from datetime import datetime, timedelta
from email.utils import parsedate_to_datetime
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import feedparser

from idx_odt_radar.market.calendar import WIB, ensure_wib, now_wib
from idx_odt_radar.models import NewsItem
from idx_odt_radar.providers.cache import FileCache

DEFAULT_RSS_FEEDS: tuple[tuple[str, str], ...] = (
    ("CNBC_ID_MARKET", "https://www.cnbcindonesia.com/market/rss"),
    ("KONTAN_INVESTASI", "https://rss.kontan.co.id/news/investasi"),
    ("KONTAN_KEUANGAN", "https://rss.kontan.co.id/news/keuangan"),
)

# Common uppercase Indonesian/English 4-letter words that collide with IDX tickers
_TICKER_STOPWORDS = frozenset(
    {
        "IHSG",
        "BUMN",
        "BANK",
        "DATA",
        "CASH",
        "REAL",
        "MAIN",
        "AUTO",
        "FAST",
        "GOLD",
        "COAL",
        "BIRD",
        "HERO",
        "STAR",
        "LIFE",
        "TECH",
        "CITY",
        "HOME",
        "SAFE",
        "BISA",
        "JAYA",
        "MAJU",
        "BARA",
        "RUPS",
        "LAGI",
        "NAIK",
        "DANA",
        "BALI",
        "ASIA",
        "INDO",
        "SAHA",
        "YANG",
        "DARI",
        "PADA",
        "AKAN",
        "KINI",
        "BARU",
        "HARI",
        "TAHU",
        "LALU",
        "TAKA",
        "KALA",
        "USDA",
        "OPEC",
        "FOMC",
        "NYSE",
        "MSCI",
    }
)

_PAREN_TICKER_RE = re.compile(r"\(([A-Z]{4})\)")
_WORD_TICKER_RE = re.compile(r"\b([A-Z]{4})\b")

_RISK_PATTERNS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("UMA_WARNING", ("unusual market activity", " uma ", "(uma)", "dipantau bei", "pantauan bei")),
    ("SUSPENSION_RISK", ("suspensi", "disuspensi", "hentikan sementara", "gembok")),
    ("DILUTION_RIGHTS", ("right issue", "rights issue", "hmetd", "private placement", "pmthmetd")),
    ("DISTRESSED_LEGAL", ("pkpu", "pailit", "gagal bayar", "default", "ekuitas negatif")),
    ("EARNINGS_MISS", ("rugi bersih", "kerugian membengkak", "laba anjlok", "pendapatan turun tajam")),
)

_CATALYST_PATTERNS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("EARNINGS_SURGE", ("laba melonjak", "laba melejit", "laba bersih naik", "kinerja moncer", "cetak rekor laba")),
    ("CONTRACT_EXPANSION", ("kontrak baru", "ekspansi", "proyek strategis", "pabrik baru", "tender menang")),
    ("DIVIDEND_BUYBACK", ("dividen jumbo", "tebar dividen", "cum date", "buyback saham")),
    ("M_AND_A_STRATEGIC", ("akuisisi", "investor strategis", "caplok saham", "merger", "masuk indeks msci")),
    ("COMMODITY_SURGE", ("harga emas melesat", "harga minyak melonjak", "harga batubara naik", "nikel melesat")),
)


def classify_headline_flags(text: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    haystack = f" {text.lower()} "
    risks = [
        flag
        for flag, keywords in _RISK_PATTERNS
        if any(kw in haystack for kw in keywords)
    ]
    catalysts = [
        flag
        for flag, keywords in _CATALYST_PATTERNS
        if any(kw in haystack for kw in keywords)
    ]
    return tuple(risks), tuple(catalysts)


def extract_matched_symbols(text: str, valid_symbols: frozenset[str]) -> tuple[str, ...]:
    found: set[str] = set()
    # Parenthesized ticker notation like "(ANTM)" or "(MAIN)" is unambiguous
    for sym in _PAREN_TICKER_RE.findall(text):
        if sym in valid_symbols:
            found.add(sym)
    # Standalone uppercase 4-letter tokens excluding common stopwords
    for sym in _WORD_TICKER_RE.findall(text):
        if sym in valid_symbols and sym not in _TICKER_STOPWORDS:
            found.add(sym)
    return tuple(sorted(found))


def parse_rss_xml(
    xml_text: str,
    source: str,
    valid_symbols: frozenset[str],
    *,
    since: datetime | None = None,
) -> list[NewsItem]:
    parsed = feedparser.parse(xml_text)
    items: list[NewsItem] = []
    for entry in parsed.entries:
        title = str(entry.get("title") or "").strip()
        if not title:
            continue
        summary = str(entry.get("summary") or entry.get("description") or "").strip()
        url = str(entry.get("link") or "").strip()
        pub_dt = _parse_entry_time(entry)
        if since is not None and pub_dt < ensure_wib(since):
            continue
        combined = f"{title} {summary}"
        matched = extract_matched_symbols(combined, valid_symbols)
        risk_flags, catalyst_flags = classify_headline_flags(combined)
        items.append(
            NewsItem(
                title=title,
                source=source,
                published_at=pub_dt,
                url=url,
                summary=summary[:300],
                matched_symbols=matched,
                risk_flags=risk_flags,
                catalyst_flags=catalyst_flags,
            )
        )
    return items


def _parse_entry_time(entry) -> datetime:
    raw = entry.get("published") or entry.get("updated")
    if raw:
        try:
            return ensure_wib(parsedate_to_datetime(str(raw)))
        except (TypeError, ValueError):
            pass
    struct = entry.get("published_parsed") or entry.get("updated_parsed")
    if struct:
        try:
            return datetime(*struct[:6], tzinfo=WIB)
        except Exception:
            pass
    return now_wib()


class NewsProvider:
    def __init__(
        self,
        cache: FileCache,
        *,
        feeds: Sequence[tuple[str, str]] = DEFAULT_RSS_FEEDS,
        timeout_seconds: int = 12,
        cache_max_age_seconds: float = 20 * 60,
    ) -> None:
        self.cache = cache
        self.feeds = tuple(feeds)
        self.timeout_seconds = timeout_seconds
        self.cache_max_age_seconds = cache_max_age_seconds

    def fetch_recent_news(
        self,
        valid_symbols: Iterable[str],
        *,
        lookback_hours: int = 24,
        force_refresh: bool = False,
    ) -> list[NewsItem]:
        symbol_set = frozenset(s.strip().upper() for s in valid_symbols if s)
        since = now_wib() - timedelta(hours=lookback_hours)
        ttl = 0.0 if force_refresh else self.cache_max_age_seconds

        all_items: list[NewsItem] = []
        for source_name, url in self.feeds:
            raw = self.cache.read_text("rss", source_name, max_age_seconds=ttl) if ttl > 0 else None
            if raw is None:
                try:
                    req = Request(
                        url,
                        headers={
                            "User-Agent": "Mozilla/5.0 idx-odt-radar/0.1",
                            "Accept": "application/rss+xml,application/xml,text/xml",
                        },
                    )
                    with urlopen(req, timeout=self.timeout_seconds) as resp:
                        raw = resp.read().decode("utf-8", errors="replace")
                    if raw:
                        self.cache.write_text("rss", source_name, raw)
                except (HTTPError, URLError, TimeoutError, OSError):
                    raw = self.cache.read_text("rss", source_name)
            if raw:
                all_items.extend(parse_rss_xml(raw, source_name, symbol_set, since=since))

        all_items.sort(key=lambda item: item.published_at, reverse=True)
        return all_items
