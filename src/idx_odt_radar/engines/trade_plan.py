"""Tick-aligned, ARA/ARB-clamped, micro-budget IDX ODT trade plan builder."""

from __future__ import annotations

from datetime import date
from typing import Optional

from idx_odt_radar.config import Settings
from idx_odt_radar.market.idx_rules import (
    LOT_SIZE,
    add_ticks,
    calculate_lot_sizing,
    ceil_to_tick,
    floor_to_tick,
    nearest_tick,
    price_limits,
)
from idx_odt_radar.models import StockFeatureRow, TradePlan


def build_trade_plan(
    row: StockFeatureRow,
    setup_type: str,
    trade_date: date,
    settings: Settings,
) -> Optional[TradePlan]:
    """Build a realistic IDX ODT trade plan with exact ticks, ARA/ARB clamps, and lot sizing."""
    ref = nearest_tick(row.last_close)
    if ref < settings.min_price_idr or ref > settings.max_price_idr:
        return None

    arb_limit, ara_limit = price_limits(
        ref, trade_date, arb_override_pct=settings.arb_override_pct
    )

    # Volatility scale bounded to practical high-risk ODT bounds (2.5% .. 9% daily ATR)
    atr_eff = max(ref * 0.025, min(ref * 0.09, row.atr_14))

    if setup_type == "BREAKOUT_MOMENTUM":
        entry_low = floor_to_tick(ref * 0.992)
        entry_high = ceil_to_tick(ref * 1.015)
        stop_raw = entry_high - max(atr_eff * 0.65, ref * 0.022)
        tp1_raw = entry_high + max(atr_eff * 1.50, ref * 0.048)
        tp2_raw = entry_high + max(atr_eff * 2.30, ref * 0.080)
    elif setup_type == "VOLATILITY_SQUEEZE":
        entry_low = floor_to_tick(ref * 0.990)
        entry_high = ceil_to_tick(ref * 1.012)
        stop_raw = min(entry_high - ref * 0.022, row.prev_low)
        stop_raw = max(stop_raw, entry_high - max(atr_eff * 0.62, ref * 0.038))
        tp1_raw = entry_high + max(atr_eff * 1.55, ref * 0.050)
        tp2_raw = entry_high + max(atr_eff * 2.40, ref * 0.085)
    elif setup_type == "OVERSOLD_REVERSAL":
        entry_low = floor_to_tick(ref * 0.978)
        entry_high = ceil_to_tick(ref * 1.005)
        stop_raw = entry_high - max(atr_eff * 0.62, ref * 0.022)
        tp1_raw = entry_high + max(atr_eff * 1.45, ref * 0.046)
        tp2_raw = entry_high + max(atr_eff * 2.15, ref * 0.072)
    else:  # MACRO_TAILWIND | ML_RANKED | ENSEMBLE | GEMINI_AI
        entry_low = floor_to_tick(ref * 0.990)
        entry_high = ceil_to_tick(ref * 1.012)
        stop_raw = entry_high - max(atr_eff * 0.65, ref * 0.022)
        tp1_raw = entry_high + max(atr_eff * 1.50, ref * 0.048)
        tp2_raw = entry_high + max(atr_eff * 2.25, ref * 0.078)

    entry_low = max(arb_limit, min(ara_limit, entry_low))
    entry_high = max(entry_low, min(ara_limit, entry_high))

    stop_loss = max(arb_limit, floor_to_tick(stop_raw))
    if stop_loss >= entry_low:
        stop_loss = max(arb_limit, add_ticks(entry_low, -2))
    if stop_loss >= entry_high:
        return None

    tp1 = min(ara_limit, ceil_to_tick(tp1_raw))
    tp2 = min(ara_limit, ceil_to_tick(max(tp2_raw, add_ticks(tp1, 2))))
    if tp1 <= entry_high:
        return None

    # Realistic net reward-to-risk accounting for round-trip fees + 1-tick slippage on entry & exit
    eff_entry = add_ticks(entry_high, settings.slippage_ticks)
    eff_stop = max(arb_limit, add_ticks(stop_loss, -settings.slippage_ticks))
    eff_tp1 = max(eff_entry, add_ticks(tp1, -settings.slippage_ticks))

    fee_per_share = eff_entry * settings.round_trip_fee_pct
    net_reward = (eff_tp1 - eff_entry) - fee_per_share
    net_risk = (eff_entry - eff_stop) + fee_per_share
    if net_reward <= 0 or net_risk <= 0:
        return None
    net_rr = net_reward / net_risk
    if net_rr < settings.min_net_rr:
        return None

    sizing = calculate_lot_sizing(
        settings.capital_idr,
        entry_high,
        stop_loss,
        num_slots=settings.max_primary_picks,
        max_risk_per_trade_pct=settings.max_risk_per_trade_pct,
        buy_fee_pct=settings.buy_fee_pct,
        sell_fee_pct=settings.sell_fee_pct,
    )
    if not sizing.affordable or sizing.lots < 1:
        return None

    expected_gain_tp1 = max(0.0, (tp1 - entry_high) * sizing.lots * LOT_SIZE - sizing.fee_drag_idr)

    return TradePlan(
        symbol=row.symbol,
        reference_close=ref,
        entry_low=entry_low,
        entry_high=entry_high,
        stop_loss=stop_loss,
        tp1=tp1,
        tp2=tp2,
        time_stop="15:50 WIB",
        lots=sizing.lots,
        estimated_cost_idr=sizing.estimated_cost_idr,
        max_loss_idr=sizing.max_loss_idr,
        expected_gain_tp1_idr=round(expected_gain_tp1, 2),
        fee_drag_idr=sizing.fee_drag_idr,
        net_rr_tp1=round(net_rr, 2),
        ara_limit=ara_limit,
        arb_limit=arb_limit,
        affordable=True,
    )
