"""Chronological 5-minute intraday replay grader with realistic IDX fills, slippage, and SL-first tie-breaking."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date
from typing import Any, Optional

from idx_odt_radar.config import Settings
from idx_odt_radar.market.calendar import ENTRY_WINDOW_END, FORCE_EXIT_TIME, SESSION_OPEN
from idx_odt_radar.market.idx_rules import LOT_SIZE, add_ticks, price_limits
from idx_odt_radar.models import DailyBar, GradeOutcome, IntradayBar


def compute_ihsg_intraday_return_pct(
    ihsg_5m: Sequence[IntradayBar],
    trade_date: date,
    ihsg_daily: Sequence[DailyBar] = (),
) -> Optional[float]:
    day_bars = [
        b
        for b in ihsg_5m
        if b.timestamp.date() == trade_date
        and SESSION_OPEN <= b.timestamp.time() <= FORCE_EXIT_TIME
    ]
    if day_bars and day_bars[0].open > 0:
        return round(((day_bars[-1].close - day_bars[0].open) / day_bars[0].open) * 100.0, 3)

    for bar in ihsg_daily:
        if bar.date == trade_date and bar.open > 0:
            return round(((bar.close - bar.open) / bar.open) * 100.0, 3)
    return None


def _net_metrics(
    entry_price: float,
    exit_price: float,
    lots: int,
    settings: Settings,
) -> tuple[float, float, float]:
    shares = lots * LOT_SIZE
    gross_buy = entry_price * shares
    gross_sell = exit_price * shares
    gross_ret_pct = ((exit_price - entry_price) / entry_price) * 100.0
    fees = gross_buy * settings.buy_fee_pct + gross_sell * settings.sell_fee_pct
    net_pnl_idr = (gross_sell - gross_buy) - fees
    net_ret_pct = (net_pnl_idr / gross_buy) * 100.0 if gross_buy > 0 else 0.0
    return round(gross_ret_pct, 3), round(net_ret_pct, 3), round(net_pnl_idr, 2)


def grade_pick_with_5m_bars(
    pick: dict[str, Any],
    bars_5m: Sequence[IntradayBar],
    trade_date: date,
    settings: Settings,
    *,
    ihsg_intraday_return_pct: Optional[float] = None,
) -> GradeOutcome:
    """Replay actual 5-minute WIB bars chronologically to grade an ODT pick honestly."""
    pick_id = int(pick["pick_id"])
    symbol = str(pick["symbol"])
    engine_name = str(pick["engine_name"])
    entry_low = float(pick["entry_low"])
    entry_high = float(pick["entry_high"])
    stop_loss = float(pick["stop_loss"])
    tp1 = float(pick["tp1"])
    tp2 = float(pick["tp2"])
    lots = int(pick["lots"])

    ref_close = float((pick.get("rationale") or {}).get("reference_close") or entry_high)
    arb_limit, ara_limit = price_limits(
        ref_close, trade_date, arb_override_pct=settings.arb_override_pct
    )

    session_bars = sorted(
        [b for b in bars_5m if b.timestamp.date() == trade_date and b.timestamp.time() >= SESSION_OPEN],
        key=lambda b: b.timestamp,
    )
    if not session_bars:
        return GradeOutcome(
            pick_id=pick_id,
            symbol=symbol,
            engine_name=engine_name,
            status="NO_DATA",
            data_source="5M_INTRADAY",
            fill_price=None,
            fill_time_wib=None,
            exit_price=None,
            exit_time_wib=None,
            gross_return_pct=0.0,
            net_return_pct=0.0,
            net_pnl_idr=0.0,
            ihsg_intraday_return_pct=ihsg_intraday_return_pct,
        )

    compact_path = tuple(
        {
            "t": b.timestamp.strftime("%H:%M"),
            "o": round(b.open, 2),
            "h": round(b.high, 2),
            "l": round(b.low, 2),
            "c": round(b.close, 2),
            "v": b.volume,
        }
        for b in session_bars
    )

    # Step 1: Check 09:00 - 10:30 WIB entry window
    entry_bars = [b for b in session_bars if b.timestamp.time() <= ENTRY_WINDOW_END]
    fill_idx: Optional[int] = None
    fill_price: Optional[float] = None
    fill_time_wib: Optional[str] = None
    opened_above_zone = bool(entry_bars and entry_bars[0].open > entry_high)

    for idx, bar in enumerate(session_bars):
        if bar.timestamp.time() > ENTRY_WINDOW_END:
            break
        # Check if price traded inside [entry_low, entry_high]
        if bar.low <= entry_high and bar.high >= entry_low:
            if entry_low <= bar.open <= entry_high:
                raw_fill = bar.open
            elif bar.open > entry_high:
                raw_fill = entry_high
            else:
                raw_fill = entry_low
            fill_price = min(ara_limit, add_ticks(raw_fill, settings.slippage_ticks))
            fill_idx = idx
            fill_time_wib = bar.timestamp.strftime("%H:%M")
            break

    if fill_idx is None or fill_price is None:
        status = "MISSED_GAP_UP" if opened_above_zone else "MISSED_NO_TOUCH"
        return GradeOutcome(
            pick_id=pick_id,
            symbol=symbol,
            engine_name=engine_name,
            status=status,
            data_source="5M_INTRADAY",
            fill_price=None,
            fill_time_wib=None,
            exit_price=None,
            exit_time_wib=None,
            gross_return_pct=0.0,
            net_return_pct=0.0,
            net_pnl_idr=0.0,
            ihsg_intraday_return_pct=ihsg_intraday_return_pct,
            intraday_path=compact_path,
        )

    # Step 2: Chronological exit simulation up to 15:50 WIB
    exit_price: Optional[float] = None
    exit_time_wib: Optional[str] = None
    status = "LOSS_TIME"
    same_bar_conflict = False
    tp2_reached = False
    arb_lock_warning = False

    post_fill_bars = [
        b for b in session_bars[fill_idx:] if b.timestamp.time() <= FORCE_EXIT_TIME
    ]
    if not post_fill_bars:
        post_fill_bars = [session_bars[fill_idx]]

    # Track whether TP2 was ever hit after entry
    for b in post_fill_bars:
        if b.high >= tp2:
            tp2_reached = True
            break

    for bar in post_fill_bars:
        hit_sl = bar.low <= stop_loss
        hit_tp1 = bar.high >= tp1

        if hit_sl and hit_tp1:
            # Worst-case conservative tie-breaker: assume Stop Loss hit first!
            same_bar_conflict = True
            exit_price = max(arb_limit, add_ticks(stop_loss, -settings.slippage_ticks))
            exit_time_wib = bar.timestamp.strftime("%H:%M")
            status = "LOSS_SL"
            break
        if hit_sl:
            exit_price = max(arb_limit, add_ticks(stop_loss, -settings.slippage_ticks))
            exit_time_wib = bar.timestamp.strftime("%H:%M")
            status = "LOSS_SL"
            break
        if hit_tp1:
            exit_price = max(arb_limit, add_ticks(tp1, -settings.slippage_ticks))
            exit_time_wib = bar.timestamp.strftime("%H:%M")
            status = "WIN_TP2" if bar.high >= tp2 else "WIN_TP1"
            break

    if exit_price is None:
        last_bar = post_fill_bars[-1]
        exit_price = max(arb_limit, add_ticks(last_bar.close, -settings.slippage_ticks))
        exit_time_wib = last_bar.timestamp.strftime("%H:%M")
        gross_ret, net_ret, net_pnl = _net_metrics(fill_price, exit_price, lots, settings)
        status = "WIN_TIME" if net_pnl > 0 else "LOSS_TIME"
    else:
        gross_ret, net_ret, net_pnl = _net_metrics(fill_price, exit_price, lots, settings)

    if exit_price <= add_ticks(arb_limit, 1):
        arb_lock_warning = True

    return GradeOutcome(
        pick_id=pick_id,
        symbol=symbol,
        engine_name=engine_name,
        status=status,
        data_source="5M_INTRADAY",
        fill_price=round(fill_price, 2),
        fill_time_wib=fill_time_wib,
        exit_price=round(exit_price, 2),
        exit_time_wib=exit_time_wib,
        gross_return_pct=gross_ret,
        net_return_pct=net_ret,
        net_pnl_idr=net_pnl,
        same_bar_conflict=same_bar_conflict,
        arb_lock_warning=arb_lock_warning,
        tp2_reached=tp2_reached,
        ihsg_intraday_return_pct=ihsg_intraday_return_pct,
        intraday_path=compact_path,
    )


def grade_pick_with_daily_bar(
    pick: dict[str, Any],
    day_bar: Optional[DailyBar],
    trade_date: date,
    settings: Settings,
    *,
    ihsg_intraday_return_pct: Optional[float] = None,
) -> GradeOutcome:
    """Conservative daily-OHLC fallback grader when 5m bars are unavailable."""
    pick_id = int(pick["pick_id"])
    symbol = str(pick["symbol"])
    engine_name = str(pick["engine_name"])
    entry_low = float(pick["entry_low"])
    entry_high = float(pick["entry_high"])
    stop_loss = float(pick["stop_loss"])
    tp1 = float(pick["tp1"])
    tp2 = float(pick["tp2"])
    lots = int(pick["lots"])

    if day_bar is None:
        return GradeOutcome(
            pick_id=pick_id,
            symbol=symbol,
            engine_name=engine_name,
            status="NO_DATA",
            data_source="DAILY_FALLBACK",
            fill_price=None,
            fill_time_wib=None,
            exit_price=None,
            exit_time_wib=None,
            gross_return_pct=0.0,
            net_return_pct=0.0,
            net_pnl_idr=0.0,
            ihsg_intraday_return_pct=ihsg_intraday_return_pct,
        )

    ref_close = float((pick.get("rationale") or {}).get("reference_close") or entry_high)
    arb_limit, ara_limit = price_limits(
        ref_close, trade_date, arb_override_pct=settings.arb_override_pct
    )

    if day_bar.open > entry_high and day_bar.low > entry_high:
        return GradeOutcome(
            pick_id=pick_id,
            symbol=symbol,
            engine_name=engine_name,
            status="MISSED_GAP_UP",
            data_source="DAILY_FALLBACK",
            fill_price=None,
            fill_time_wib=None,
            exit_price=None,
            exit_time_wib=None,
            gross_return_pct=0.0,
            net_return_pct=0.0,
            net_pnl_idr=0.0,
            ihsg_intraday_return_pct=ihsg_intraday_return_pct,
        )

    if day_bar.high < entry_low or day_bar.low > entry_high:
        return GradeOutcome(
            pick_id=pick_id,
            symbol=symbol,
            engine_name=engine_name,
            status="MISSED_NO_TOUCH",
            data_source="DAILY_FALLBACK",
            fill_price=None,
            fill_time_wib=None,
            exit_price=None,
            exit_time_wib=None,
            gross_return_pct=0.0,
            net_return_pct=0.0,
            net_pnl_idr=0.0,
            ihsg_intraday_return_pct=ihsg_intraday_return_pct,
        )

    raw_fill = day_bar.open if entry_low <= day_bar.open <= entry_high else entry_high
    fill_price = min(ara_limit, add_ticks(raw_fill, settings.slippage_ticks))

    hit_sl = day_bar.low <= stop_loss
    hit_tp1 = day_bar.high >= tp1
    same_bar_conflict = hit_sl and hit_tp1

    if hit_sl:
        exit_price = max(arb_limit, add_ticks(stop_loss, -settings.slippage_ticks))
        status = "LOSS_SL"
    elif hit_tp1:
        exit_price = max(arb_limit, add_ticks(tp1, -settings.slippage_ticks))
        status = "WIN_TP2" if day_bar.high >= tp2 else "WIN_TP1"
    else:
        exit_price = max(arb_limit, add_ticks(day_bar.close, -settings.slippage_ticks))
        gross_ret, net_ret, net_pnl = _net_metrics(fill_price, exit_price, lots, settings)
        status = "WIN_TIME" if net_pnl > 0 else "LOSS_TIME"
        return GradeOutcome(
            pick_id=pick_id,
            symbol=symbol,
            engine_name=engine_name,
            status=status,
            data_source="DAILY_FALLBACK",
            fill_price=round(fill_price, 2),
            fill_time_wib="09:00",
            exit_price=round(exit_price, 2),
            exit_time_wib="15:50",
            gross_return_pct=gross_ret,
            net_return_pct=net_ret,
            net_pnl_idr=net_pnl,
            same_bar_conflict=same_bar_conflict,
            arb_lock_warning=exit_price <= add_ticks(arb_limit, 1),
            tp2_reached=day_bar.high >= tp2,
            ihsg_intraday_return_pct=ihsg_intraday_return_pct,
        )

    gross_ret, net_ret, net_pnl = _net_metrics(fill_price, exit_price, lots, settings)
    return GradeOutcome(
        pick_id=pick_id,
        symbol=symbol,
        engine_name=engine_name,
        status=status,
        data_source="DAILY_FALLBACK",
        fill_price=round(fill_price, 2),
        fill_time_wib="09:00",
        exit_price=round(exit_price, 2),
        exit_time_wib="15:50",
        gross_return_pct=gross_ret,
        net_return_pct=net_ret,
        net_pnl_idr=net_pnl,
        same_bar_conflict=same_bar_conflict,
        arb_lock_warning=exit_price <= add_ticks(arb_limit, 1),
        tp2_reached=day_bar.high >= tp2,
        ihsg_intraday_return_pct=ihsg_intraday_return_pct,
    )
