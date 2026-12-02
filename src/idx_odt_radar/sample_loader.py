"""Deterministic offline sample dataset generator & loader for --sample runs and pytest."""

from __future__ import annotations

import json
import math
import random
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Any

from idx_odt_radar.config import SAMPLE_DATA_DIR
from idx_odt_radar.market.calendar import WIB, is_trading_day
from idx_odt_radar.market.idx_rules import nearest_tick
from idx_odt_radar.models import DailyBar, IntradayBar, MacroSnapshot, NewsItem, StockInfo
from idx_odt_radar.providers.macro import build_macro_snapshot
from idx_odt_radar.providers.news import parse_rss_xml

SAMPLE_UNIVERSE: tuple[tuple[str, str, str, str, bool, float, str], ...] = (
    # symbol, name, sector, board, is_fca, base_price, behavior_profile
    ("ANTM", "Aneka Tambang Tbk", "GOLD_METALS", "Utama", False, 1650.0, "breakout"),
    ("MDKA", "Merdeka Copper Gold Tbk", "GOLD_METALS", "Utama", False, 2380.0, "squeeze"),
    ("BRMS", "Bumi Resources Minerals Tbk", "GOLD_METALS", "Pengembangan", False, 340.0, "breakout"),
    ("PTBA", "Bukit Asam Tbk", "COAL_ENERGY", "Utama", False, 2820.0, "macro_leader"),
    ("BUMI", "Bumi Resources Tbk", "COAL_ENERGY", "Pengembangan", False, 142.0, "reversion"),
    ("MEDC", "Medco Energi Internasional Tbk", "OIL_GAS", "Utama", False, 1290.0, "breakout"),
    ("ELSA", "Elnusa Tbk", "OIL_GAS", "Utama", False, 486.0, "squeeze"),
    ("WIFI", "Solusi Sinergi Digital Tbk", "TECH_DIGITAL", "Pengembangan", False, 410.0, "reversion"),
    ("GOTO", "GoTo Gojek Tokopedia Tbk", "TECH_DIGITAL", "Ekonomi Baru", False, 74.0, "choppy"),
    ("ARTO", "Bank Jago Tbk", "BANKS_FINANCE", "Utama", False, 2650.0, "squeeze"),
    ("ACES", "Aspirasi Hidup Indonesia Tbk", "CONSUMER_RETAIL", "Utama", False, 820.0, "choppy"),
    ("BBCA", "Bank Central Asia Tbk", "BANKS_FINANCE", "Utama", False, 9850.0, "too_expensive"),
    ("FCAF", "Contoh FCA Watchlist Tbk", "OTHER", "Pemantauan Khusus", True, 180.0, "fca_board"),
    ("FCAP", "Contoh Periodic Auction Tbk", "OTHER", "Pengembangan", False, 220.0, "fca_intraday"),
)

SAMPLE_RSS_XML = """<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0"><channel><title>IDX ODT Sample Market News</title>
<item>
  <title>Harga Emas Melesat, ANTM dan BRMS Cetak Rekor Laba dan Kontrak Baru</title>
  <link>https://example.local/news/antm-brms</link>
  <description>Kenaikan emas global mendorong sentimen positif saham (ANTM) dan (BRMS).</description>
  <pubDate>Tue, 01 Dec 2026 21:15:00 +0700</pubDate>
</item>
<item>
  <title>Saham MEDC Raih Ekspansi Blok Migas Baru di Tengah Minyak Melonjak</title>
  <link>https://example.local/news/medc</link>
  <description>Ekspansi produksi menopang kinerja (MEDC) dan (ELSA).</description>
  <pubDate>Tue, 01 Dec 2026 20:30:00 +0700</pubDate>
</item>
<item>
  <title>BEI Pantau Pergerakan Saham GOTO Masuk Unusual Market Activity (UMA)</title>
  <link>https://example.local/news/goto-uma</link>
  <description>Pengumuman UMA dari BEI untuk saham (GOTO) akibat volatilitas tidak wajar.</description>
  <pubDate>Tue, 01 Dec 2026 19:00:00 +0700</pubDate>
</item>
</channel></rss>
"""


def _trading_dates(end_date: date, count: int) -> list[date]:
    days: list[date] = []
    cur = end_date
    while len(days) < count:
        if is_trading_day(cur):
            days.append(cur)
        cur -= timedelta(days=1)
    days.reverse()
    return days


def generate_sample_bundle(
    *,
    trade_date: date = date(2026, 12, 2),
    history_days: int = 80,
) -> dict[str, Any]:
    """Build deterministic multi-month daily + 5m intraday + macro + news offline bundle."""
    rng = random.Random(20261202)
    dates = _trading_dates(trade_date, history_days)
    prev_session = dates[-2]

    universe: list[StockInfo] = [
        StockInfo(symbol=s, name=n, sector=sec, board=brd, is_fca=fca)
        for s, n, sec, brd, fca, _, _ in SAMPLE_UNIVERSE
    ]

    # IHSG composite series
    ihsg_bars: list[DailyBar] = []
    ihsg_p = 7320.0
    for d in dates:
        drift = rng.uniform(-0.008, 0.009)
        o = ihsg_p * (1.0 + rng.uniform(-0.003, 0.003))
        c = o * (1.0 + drift)
        h = max(o, c) * (1.0 + rng.uniform(0.002, 0.007))
        lo = min(o, c) * (1.0 - rng.uniform(0.002, 0.007))
        ihsg_bars.append(DailyBar("IHSG", d, round(o, 2), round(h, 2), round(lo, 2), round(c, 2), 18_000_000_000))
        ihsg_p = c

    daily_bars: dict[str, list[DailyBar]] = {}
    intraday_5m: dict[str, list[IntradayBar]] = {}

    for sym, _name, _sec, _brd, _fca, base_price, profile in SAMPLE_UNIVERSE:
        bars: list[DailyBar] = []
        price = base_price
        base_vol = max(8_000_000, int(18_000_000_000 / max(50.0, base_price)))

        for idx, d in enumerate(dates):
            is_prev = d == prev_session
            is_today = d == trade_date

            # Inject distinct realistic technical profiles on the pre-open reference day
            if is_prev and profile == "breakout":
                o = nearest_tick(price * 1.005)
                lo = nearest_tick(o * 0.992)
                c = nearest_tick(o * 1.052)
                h = nearest_tick(c * 1.005)
                vol = int(base_vol * 2.6)
            elif is_prev and profile == "squeeze":
                o = nearest_tick(price * 0.998)
                c = nearest_tick(price * 1.006)
                h = nearest_tick(c * 1.003)
                lo = nearest_tick(o * 0.997)
                vol = int(base_vol * 1.35)
            elif is_prev and profile == "reversion":
                # Sharp 3-day flush ending with lower-wick buyer defense
                o = nearest_tick(price * 0.985)
                lo = nearest_tick(price * 0.935)
                c = nearest_tick(price * 0.968)
                h = nearest_tick(o * 1.005)
                vol = int(base_vol * 2.1)
            elif is_prev and profile == "macro_leader":
                o = nearest_tick(price * 1.002)
                lo = nearest_tick(price * 0.994)
                c = nearest_tick(price * 1.028)
                h = nearest_tick(c * 1.004)
                vol = int(base_vol * 1.9)
            elif is_today and profile in ("breakout", "macro_leader"):
                # Clean intraday rally hitting TP1 on trade_date
                o = nearest_tick(price * 1.004)
                lo = nearest_tick(o * 0.990)
                h = nearest_tick(o * 1.085)
                c = nearest_tick(o * 1.062)
                vol = int(base_vol * 2.2)
            elif is_today and profile == "squeeze":
                # Volatile breakout hitting TP1
                o = nearest_tick(price * 1.002)
                lo = nearest_tick(o * 0.992)
                h = nearest_tick(o * 1.078)
                c = nearest_tick(o * 1.055)
                vol = int(base_vol * 2.0)
            elif is_today and profile == "reversion":
                # Stop-loss whipsaw day to verify honest LOSS_SL grading
                o = nearest_tick(price * 1.000)
                h = nearest_tick(o * 1.015)
                lo = nearest_tick(o * 0.950)
                c = nearest_tick(o * 0.960)
                vol = int(base_vol * 1.8)
            else:
                wave = 0.012 * math.sin(idx / 4.0)
                if profile == "reversion" and idx >= len(dates) - 4 and not is_today:
                    ret = -0.032
                elif profile == "squeeze" and idx >= len(dates) - 7 and not is_today:
                    ret = rng.uniform(-0.008, 0.009)
                else:
                    ret = wave + rng.uniform(-0.032, 0.036)
                o = nearest_tick(price * (1.0 + rng.uniform(-0.008, 0.008)))
                c = nearest_tick(max(50.0, o * (1.0 + ret)))
                amp = 0.012 if (profile == "squeeze" and idx >= len(dates) - 7) else rng.uniform(0.015, 0.042)
                h = nearest_tick(max(o, c) * (1.0 + amp * 0.6))
                lo = nearest_tick(max(50.0, min(o, c) * (1.0 - amp * 0.6)))
                vol = int(base_vol * rng.uniform(0.7, 1.5))

            bars.append(DailyBar(sym, d, o, h, lo, c, vol))
            price = c

        daily_bars[sym] = bars

        # Generate 5m intraday bars for last 5 sessions
        bars_5m: list[IntradayBar] = []
        for d_bar in bars[-5:]:
            if profile == "fca_intraday":
                # Periodic Call Auction signature: only 5 auction clearing minutes per day
                auction_times = (time(9, 55), time(10, 55), time(11, 55), time(14, 55), time(15, 55))
                for t in auction_times:
                    ts = datetime.combine(d_bar.date, t, tzinfo=WIB)
                    bars_5m.append(
                        IntradayBar(sym, ts, d_bar.open, d_bar.high, d_bar.low, d_bar.close, max(1000, d_bar.volume // 5))
                    )
                continue

            slots = _regular_5m_slots()
            n_slots = len(slots)
            cur_p = d_bar.open
            for s_idx, slot_t in enumerate(slots):
                frac = s_idx / max(1, n_slots - 1)
                ts = datetime.combine(d_bar.date, slot_t, tzinfo=WIB)
                if d_bar.date == trade_date and profile in ("breakout", "squeeze", "macro_leader"):
                    # Dip slightly around 09:10 then rally smoothly to high by 11:30
                    if frac < 0.08:
                        target = d_bar.open * 0.996
                    elif frac < 0.55:
                        target = d_bar.open + (d_bar.high - d_bar.open) * ((frac - 0.08) / 0.47)
                    else:
                        target = d_bar.high - (d_bar.high - d_bar.close) * ((frac - 0.55) / 0.45)
                elif d_bar.date == trade_date and profile == "reversion":
                    # Fill near open then break down to low by 10:40
                    if frac < 0.35:
                        target = d_bar.open - (d_bar.open - d_bar.low) * (frac / 0.35)
                    else:
                        target = d_bar.low + (d_bar.close - d_bar.low) * ((frac - 0.35) / 0.65)
                else:
                    # Prior-day late-session surge for breakout stocks
                    if d_bar.date == prev_session and profile == "breakout" and slot_t >= time(15, 0):
                        target = d_bar.close
                    else:
                        target = d_bar.open + (d_bar.close - d_bar.open) * frac

                o5 = nearest_tick(cur_p)
                c5 = nearest_tick(max(50.0, target))
                h5 = nearest_tick(min(d_bar.high, max(o5, c5) * 1.003))
                l5 = nearest_tick(max(d_bar.low, min(o5, c5) * 0.997))
                v5 = max(100, d_bar.volume // n_slots)
                if d_bar.date == prev_session and profile == "breakout" and slot_t >= time(15, 0):
                    v5 = int(v5 * 2.5)
                bars_5m.append(IntradayBar(sym, ts, o5, h5, l5, c5, v5))
                cur_p = c5
        intraday_5m[sym] = bars_5m

    # IHSG 5m bars for trade_date
    ihsg_5m: list[IntradayBar] = []
    for d_bar in ihsg_bars[-5:]:
        slots = _regular_5m_slots()
        for s_idx, slot_t in enumerate(slots):
            frac = s_idx / max(1, len(slots) - 1)
            p = round(d_bar.open + (d_bar.close - d_bar.open) * frac, 2)
            ihsg_5m.append(
                IntradayBar("IHSG", datetime.combine(d_bar.date, slot_t, tzinfo=WIB), p, p * 1.001, p * 0.999, p, 100_000_000)
            )

    macro: MacroSnapshot = build_macro_snapshot(
        {
            "EIDO": 1.35,
            "SP500": 0.85,
            "NASDAQ": 1.15,
            "VIX": -6.2,
            "USDIDR": -0.30,
            "IHSG": 0.45,
            "GOLD": 1.95,
            "OIL": 2.40,
            "COPPER": 1.45,
            "COAL_BTU": 1.80,
            "COAL_WHC": 1.40,
            "BTC": 2.10,
        },
        observed_at=datetime.combine(trade_date, time(8, 0), tzinfo=WIB),
    )

    valid_symbols = frozenset(s.symbol for s in universe)
    news_items: list[NewsItem] = parse_rss_xml(SAMPLE_RSS_XML, "SAMPLE_RSS", valid_symbols)

    return {
        "trade_date": trade_date,
        "universe": universe,
        "daily_bars": daily_bars,
        "ihsg_bars": ihsg_bars,
        "intraday_5m": intraday_5m,
        "ihsg_5m": ihsg_5m,
        "macro": macro,
        "news_items": news_items,
    }


def _regular_5m_slots() -> list[time]:
    slots: list[time] = []
    # Session 1: 09:00 .. 11:55
    cur = datetime(2026, 1, 1, 9, 0)
    end1 = datetime(2026, 1, 1, 11, 55)
    while cur <= end1:
        slots.append(cur.time())
        cur += timedelta(minutes=5)
    # Session 2: 13:30 .. 15:50
    cur = datetime(2026, 1, 1, 13, 30)
    end2 = datetime(2026, 1, 1, 15, 50)
    while cur <= end2:
        slots.append(cur.time())
        cur += timedelta(minutes=5)
    return slots
