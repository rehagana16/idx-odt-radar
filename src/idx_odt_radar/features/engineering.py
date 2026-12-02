"""Deterministic 35+ feature computation from daily OHLCV, 5m microstructure, macro, and news."""

from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import date, time
from typing import Optional

import numpy as np

from idx_odt_radar.models import (
    BrokerFlowSummary,
    DailyBar,
    IntradayBar,
    MacroSnapshot,
    NewsItem,
    StockFeatureRow,
    StockInfo,
)

LAST_HOUR_START = time(15, 0)
LAST_HOUR_END = time(15, 55)


def _ema(values: np.ndarray, span: int) -> np.ndarray:
    alpha = 2.0 / (span + 1.0)
    out = np.empty_like(values, dtype=float)
    out[0] = values[0]
    for i in range(1, len(values)):
        out[i] = alpha * values[i] + (1.0 - alpha) * out[i - 1]
    return out


def _rsi(closes: np.ndarray, period: int) -> float:
    if len(closes) <= period:
        return 50.0
    deltas = np.diff(closes[-(period + 1) :])
    gains = np.where(deltas > 0, deltas, 0.0)
    losses = np.where(deltas < 0, -deltas, 0.0)
    avg_gain = float(np.mean(gains))
    avg_loss = float(np.mean(losses))
    if avg_loss == 0.0:
        return 100.0 if avg_gain > 0 else 50.0
    rs = avg_gain / avg_loss
    return float(100.0 - (100.0 / (1.0 + rs)))


def _clv(bar: DailyBar) -> float:
    rng = bar.high - bar.low
    if rng <= 0:
        return 0.0
    return float(((bar.close - bar.low) - (bar.high - bar.close)) / rng)


def _compute_atr_series(bars: Sequence[DailyBar], period: int = 14) -> np.ndarray:
    n = len(bars)
    tr = np.zeros(n, dtype=float)
    for i, bar in enumerate(bars):
        if i == 0:
            tr[i] = bar.high - bar.low
        else:
            prev_c = bars[i - 1].close
            tr[i] = max(bar.high - bar.low, abs(bar.high - prev_c), abs(bar.low - prev_c))
    atr = np.zeros(n, dtype=float)
    for i in range(n):
        start = max(0, i - period + 1)
        atr[i] = float(np.mean(tr[start : i + 1]))
    return atr


def _extract_5m_microstructure(
    bars_5m: Sequence[IntradayBar],
    target_session: date,
) -> tuple[float, float, float, bool]:
    """Compute prior-session last-hour return, last-hour volume share, and close-vs-VWAP."""
    session_bars = [b for b in bars_5m if b.timestamp.date() == target_session]
    if len(session_bars) < 6:
        return 0.0, 0.0, 0.0, False

    total_vol = sum(b.volume for b in session_bars)
    if total_vol <= 0:
        return 0.0, 0.0, 0.0, False

    pv_sum = sum(((b.high + b.low + b.close) / 3.0) * b.volume for b in session_bars)
    vwap = pv_sum / total_vol
    last_close = session_bars[-1].close
    close_vs_vwap = ((last_close - vwap) / vwap) if vwap > 0 else 0.0

    last_hour = [
        b
        for b in session_bars
        if LAST_HOUR_START <= b.timestamp.time() <= LAST_HOUR_END
    ]
    if last_hour:
        lh_open = last_hour[0].open
        lh_close = last_hour[-1].close
        lh_ret = ((lh_close - lh_open) / lh_open) if lh_open > 0 else 0.0
        lh_vol_share = sum(b.volume for b in last_hour) / total_vol
    else:
        lh_ret = 0.0
        lh_vol_share = 0.0

    return float(lh_ret), float(lh_vol_share), float(close_vs_vwap), True


def compute_stock_features(
    stock: StockInfo,
    bars: Sequence[DailyBar],
    *,
    ihsg_bars: Sequence[DailyBar] = (),
    intraday_5m: Sequence[IntradayBar] = (),
    macro: MacroSnapshot | None = None,
    broker_flow: BrokerFlowSummary | None = None,
    news_items: Sequence[NewsItem] = (),
    trade_date: date | None = None,
) -> Optional[StockFeatureRow]:
    """Compute a complete pre-open feature vector using bars strictly up to the last completed session."""
    if len(bars) < 25:
        return None

    last = bars[-1]
    prev = bars[-2]
    if last.close <= 0 or prev.close <= 0:
        return None

    closes = np.array([b.close for b in bars], dtype=float)
    highs = np.array([b.high for b in bars], dtype=float)
    lows = np.array([b.low for b in bars], dtype=float)
    vols = np.array([b.volume for b in bars], dtype=float)
    turnovers = closes * vols

    avg_turnover_20d = float(np.mean(turnovers[-20:]))

    def _ret(lookback: int) -> float:
        if len(closes) <= lookback:
            return 0.0
        base = closes[-(lookback + 1)]
        return float((closes[-1] - base) / base) if base > 0 else 0.0

    ret_1d = _ret(1)
    ret_2d = _ret(2)
    ret_3d = _ret(3)
    ret_5d = _ret(5)
    ret_10d = _ret(10)
    ret_20d = _ret(20)

    # Relative strength vs IHSG over last 5 completed sessions
    ihsg_ret_5d = 0.0
    if len(ihsg_bars) >= 6 and ihsg_bars[-6].close > 0:
        ihsg_ret_5d = float((ihsg_bars[-1].close - ihsg_bars[-6].close) / ihsg_bars[-6].close)
    rs_vs_ihsg_5d = ret_5d - ihsg_ret_5d

    # Candle microstructure
    clv_0 = _clv(last)
    clv_1 = _clv(prev)
    clv_3d_mean = float(np.mean([_clv(b) for b in bars[-3:]]))

    day_range = max(1e-9, last.high - last.low)
    body_to_range = float((last.close - last.open) / day_range)
    upper_wick_ratio = float((last.high - max(last.open, last.close)) / day_range)
    lower_wick_ratio = float((min(last.open, last.close) - last.low) / day_range)

    # Volatility & compression
    atr_series = _compute_atr_series(bars, period=14)
    atr_14 = max(1e-9, float(atr_series[-1]))
    natr_14 = atr_14 / last.close
    range_to_atr = (last.high - last.low) / atr_14

    # Parkinson volatility over last 10 days
    hl_ratios = np.maximum(1.0 + 1e-9, highs[-10:] / np.maximum(1e-9, lows[-10:]))
    parkinson_vol_10 = float(math.sqrt(np.mean(np.log(hl_ratios) ** 2) / (4.0 * math.log(2.0))))

    ranges_7 = highs[-7:] - lows[-7:]
    ranges_4 = highs[-4:] - lows[-4:]
    is_nr7 = int(ranges_7[-1] <= float(np.min(ranges_7)) + 1e-9)
    is_nr4 = int(ranges_4[-1] <= float(np.min(ranges_4)) + 1e-9)
    is_inside_day = int(last.high <= prev.high and last.low >= prev.low)

    # Bollinger Band & Keltner Channel squeeze
    sma20_series = np.array(
        [float(np.mean(closes[max(0, i - 19) : i + 1])) for i in range(len(closes))],
        dtype=float,
    )
    std20_series = np.array(
        [float(np.std(closes[max(0, i - 19) : i + 1])) for i in range(len(closes))],
        dtype=float,
    )
    bb_width_series = (4.0 * std20_series) / np.maximum(1e-9, sma20_series)
    cur_bb_w = bb_width_series[-1]
    hist_w = bb_width_series[-min(60, len(bb_width_series)) :]
    bb_width_pctile = float(np.mean(hist_w <= cur_bb_w))

    # Count consecutive Bollinger-inside-Keltner squeeze bars at end
    squeeze_days = 0
    for i in range(len(closes) - 1, max(-1, len(closes) - 15), -1):
        bb_u = sma20_series[i] + 2.0 * std20_series[i]
        bb_l = sma20_series[i] - 2.0 * std20_series[i]
        kc_u = sma20_series[i] + 1.5 * atr_series[i]
        kc_l = sma20_series[i] - 1.5 * atr_series[i]
        if bb_u <= kc_u and bb_l >= kc_l:
            squeeze_days += 1
        else:
            break

    bb_upper = sma20_series[-1] + 2.0 * std20_series[-1]
    bb_lower = sma20_series[-1] - 2.0 * std20_series[-1]
    bb_pct_b = (
        float((last.close - bb_lower) / (bb_upper - bb_lower))
        if bb_upper > bb_lower
        else 0.5
    )

    # Volume & liquidity
    med_vol_20 = float(np.median(vols[-21:-1])) if len(vols) >= 21 else float(np.median(vols))
    med_vol_5 = float(np.median(vols[-6:-1])) if len(vols) >= 6 else float(np.median(vols))
    rvol_20 = float(last.volume / med_vol_20) if med_vol_20 > 0 else 1.0
    rvol_5 = float(last.volume / med_vol_5) if med_vol_5 > 0 else 1.0

    # OBV 10-day z-score
    signed_vol = np.zeros(len(bars), dtype=float)
    for i in range(1, len(bars)):
        if closes[i] > closes[i - 1]:
            signed_vol[i] = vols[i]
        elif closes[i] < closes[i - 1]:
            signed_vol[i] = -vols[i]
    obv = np.cumsum(signed_vol)
    obv_win = obv[-10:]
    obv_std = float(np.std(obv_win))
    obv_zscore_10 = float((obv[-1] - float(np.mean(obv_win))) / obv_std) if obv_std > 0 else 0.0

    # Amihud illiquidity (scaled by 1e9 for numeric stability)
    daily_rets = np.abs(np.diff(closes[-21:]) / np.maximum(1e-9, closes[-21:-1]))
    illiq_vals = daily_rets / np.maximum(1.0, turnovers[-20:])
    amihud_illiq = float(np.mean(illiq_vals) * 1e9)

    # Moving averages & RSI
    ema9 = _ema(closes, 9)
    ema21 = _ema(closes, 21)
    sma50 = float(np.mean(closes[-50:])) if len(closes) >= 50 else float(np.mean(closes))

    dist_ema9_pct = float((last.close - ema9[-1]) / ema9[-1]) if ema9[-1] > 0 else 0.0
    dist_ema21_pct = float((last.close - ema21[-1]) / ema21[-1]) if ema21[-1] > 0 else 0.0
    dist_sma50_pct = float((last.close - sma50) / sma50) if sma50 > 0 else 0.0
    recent_high_20d = float(np.max(highs[-20:]))
    recent_low_5d = float(np.min(lows[-5:]))
    dist_high_20d_pct = (
        float((last.close - recent_high_20d) / recent_high_20d)
        if recent_high_20d > 0
        else 0.0
    )
    ema9_above_ema21 = int(ema9[-1] > ema21[-1])

    rsi_2 = _rsi(closes, 2)
    rsi_14 = _rsi(closes, 14)

    # Intraday 5m prior-session microstructure
    lh_ret, lh_vol_share, close_vs_vwap, has_5m = _extract_5m_microstructure(
        intraday_5m, last.date
    )

    # Macro & sector tailwind
    sector_tailwind = 0.0
    eido_ret = 0.0
    sp500_ret = 0.0
    vix_chg = 0.0
    usdidr_chg = 0.0
    if macro is not None:
        sector_tailwind = float(macro.sector_tailwinds.get(stock.sector, macro.sector_tailwinds.get("OTHER", 0.0)))
        eido_ret = float(macro.eido_ret_pct or 0.0)
        sp500_ret = float(macro.sp500_ret_pct or 0.0)
        vix_chg = float(macro.vix_chg_pct or 0.0)
        usdidr_chg = float(macro.usdidr_chg_pct or 0.0)

    broker_acc_score = float(broker_flow.net_top3_ratio) if broker_flow is not None else 0.0

    # News catalyst / risk flags matched to this symbol
    matched_news = [n for n in news_items if stock.symbol in n.matched_symbols]
    risk_flags: list[str] = []
    catalyst_score = 0.0
    headlines: list[str] = []
    for item in matched_news[:5]:
        headlines.append(item.title)
        for rf in item.risk_flags:
            if rf not in risk_flags:
                risk_flags.append(rf)
            catalyst_score -= 1.5
        for _cf in item.catalyst_flags:
            catalyst_score += 1.0

    eff_trade_date = trade_date or last.date
    day_of_week = eff_trade_date.weekday()

    return StockFeatureRow(
        symbol=stock.symbol,
        name=stock.name,
        sector=stock.sector,
        as_of_date=last.date,
        last_close=round(last.close, 2),
        avg_turnover_20d=round(avg_turnover_20d, 2),
        ret_1d=round(ret_1d, 5),
        ret_2d=round(ret_2d, 5),
        ret_3d=round(ret_3d, 5),
        ret_5d=round(ret_5d, 5),
        ret_10d=round(ret_10d, 5),
        ret_20d=round(ret_20d, 5),
        rs_vs_ihsg_5d=round(rs_vs_ihsg_5d, 5),
        clv_0=round(clv_0, 4),
        clv_1=round(clv_1, 4),
        clv_3d_mean=round(clv_3d_mean, 4),
        body_to_range=round(body_to_range, 4),
        upper_wick_ratio=round(upper_wick_ratio, 4),
        lower_wick_ratio=round(lower_wick_ratio, 4),
        atr_14=round(atr_14, 4),
        natr_14=round(natr_14, 5),
        parkinson_vol_10=round(parkinson_vol_10, 5),
        range_to_atr=round(range_to_atr, 4),
        is_nr7=is_nr7,
        is_nr4=is_nr4,
        is_inside_day=is_inside_day,
        bb_width_pctile=round(bb_width_pctile, 4),
        keltner_squeeze_days=squeeze_days,
        rvol_20=round(rvol_20, 4),
        rvol_5=round(rvol_5, 4),
        obv_zscore_10=round(obv_zscore_10, 4),
        amihud_illiq=round(amihud_illiq, 6),
        rsi_2=round(rsi_2, 2),
        rsi_14=round(rsi_14, 2),
        bb_pct_b=round(bb_pct_b, 4),
        dist_ema9_pct=round(dist_ema9_pct, 5),
        dist_ema21_pct=round(dist_ema21_pct, 5),
        dist_sma50_pct=round(dist_sma50_pct, 5),
        dist_high_20d_pct=round(dist_high_20d_pct, 5),
        ema9_above_ema21=ema9_above_ema21,
        last_hour_ret=round(lh_ret, 5),
        last_hour_vol_share=round(lh_vol_share, 4),
        close_vs_vwap_pct=round(close_vs_vwap, 5),
        day_of_week=day_of_week,
        sector_tailwind=round(sector_tailwind, 4),
        eido_ret_pct=round(eido_ret, 3),
        sp500_ret_pct=round(sp500_ret, 3),
        vix_chg_pct=round(vix_chg, 3),
        usdidr_chg_pct=round(usdidr_chg, 3),
        broker_acc_score=round(broker_acc_score, 4),
        prev_high=round(last.high, 2),
        prev_low=round(last.low, 2),
        recent_low_5d=round(recent_low_5d, 2),
        recent_high_20d=round(recent_high_20d, 2),
        has_5m_microstructure=has_5m,
        news_catalyst_score=round(catalyst_score, 2),
        news_risk_flags=tuple(risk_flags),
        news_headlines=tuple(headlines),
    )
