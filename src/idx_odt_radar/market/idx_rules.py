"""IDX market rules: Rule II-A price ticks, Kep-00136 ARA/ARB limits, and 100-share lot sizing."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from math import ceil, floor

LOT_SIZE = 100

_TICK_BANDS = ((200, 1), (500, 2), (2000, 5), (5000, 10))
_TOP_TICK = 25

ASYMMETRIC_FROM = date(2025, 4, 8)
PHASE_ONE_FROM = date(2026, 9, 28)
SYMMETRIC_FROM = date(2027, 1, 1)
_ASYMMETRIC_LOWER = 0.15
_PRE_PHASE_ONE_MIN_PRICE = 50
_NOMINAL_BAND_CEILING = 10
_NOMINAL_STEP = 1
_MIN_PRICE = 1


def price_tick(price: float) -> int:
    """Return IDX Rule II-A price fraction for the band containing ``price``."""
    for ceiling, tick in _TICK_BANDS:
        if price < ceiling:
            return tick
    return _TOP_TICK


def _steps(price: float, tick: int) -> float:
    steps = price / tick
    nearest = round(steps)
    return float(nearest) if abs(steps - nearest) < 1e-6 else steps


def floor_to_tick(price: float) -> float:
    """Largest valid IDX tick price at or below ``price``."""
    if price <= _MIN_PRICE:
        return float(_MIN_PRICE)
    tick = price_tick(price)
    return float(max(_MIN_PRICE, floor(_steps(price, tick)) * tick))


def ceil_to_tick(price: float) -> float:
    """Smallest valid IDX tick price at or above ``price``."""
    if price <= _MIN_PRICE:
        return float(_MIN_PRICE)
    tick = price_tick(price)
    return float(max(_MIN_PRICE, ceil(_steps(price, tick)) * tick))


def nearest_tick(price: float) -> float:
    """Closest valid IDX tick price, rounding halves up."""
    if price <= _MIN_PRICE:
        return float(_MIN_PRICE)
    tick = price_tick(price)
    return float(max(_MIN_PRICE, floor(_steps(price, tick) + 0.5) * tick))


def add_ticks(price: float, ticks: int) -> float:
    """Step ``price`` by ``ticks`` valid IDX increments across band boundaries."""
    current = nearest_tick(price)
    if ticks == 0:
        return current
    if ticks > 0:
        for _ in range(ticks):
            current += price_tick(current)
        return float(current)
    for _ in range(-ticks):
        if current <= _MIN_PRICE:
            return float(_MIN_PRICE)
        # Moving down from a band boundary uses the lower band's tick size.
        down_tick = price_tick(current - 1e-6)
        current = max(float(_MIN_PRICE), current - down_tick)
    return float(current)


def _upper_pct(reference: float) -> float:
    if reference <= 200:
        return 0.35
    if reference <= 5000:
        return 0.25
    return 0.20


def price_limits(
    reference: float,
    session: date,
    arb_override_pct: float | None = None,
) -> tuple[float, float]:
    """Regular-board IDX auto-reject limits ``(arb_lower, ara_upper)`` around ``reference``."""
    if reference <= _NOMINAL_BAND_CEILING:
        lower = ceil_to_tick(max(float(_MIN_PRICE), reference - _NOMINAL_STEP))
        upper = floor_to_tick(reference + _NOMINAL_STEP)
        return lower, upper

    upper_pct = _upper_pct(reference)
    if arb_override_pct is not None and 0.01 <= arb_override_pct <= 0.50:
        lower_pct = arb_override_pct
    elif session >= SYMMETRIC_FROM:
        lower_pct = upper_pct
    else:
        lower_pct = _ASYMMETRIC_LOWER

    lower = ceil_to_tick(reference * (1.0 - lower_pct))
    if session < PHASE_ONE_FROM:
        lower = max(lower, float(_PRE_PHASE_ONE_MIN_PRICE))
    upper = floor_to_tick(reference * (1.0 + upper_pct))
    return lower, upper


@dataclass(frozen=True)
class LotSizingResult:
    lots: int
    shares: int
    estimated_cost_idr: float
    max_loss_idr: float
    fee_drag_idr: float
    affordable: bool


def calculate_lot_sizing(
    capital_idr: float,
    entry_price: float,
    stop_price: float,
    *,
    num_slots: int = 3,
    max_risk_per_trade_pct: float = 0.04,
    buy_fee_pct: float = 0.0015,
    sell_fee_pct: float = 0.0025,
) -> LotSizingResult:
    """Compute exact 100-share IDX lot sizing for a micro-budget ODT trade."""
    if entry_price <= 0 or capital_idr <= 0:
        return LotSizingResult(0, 0, 0.0, 0.0, 0.0, False)

    cost_per_lot = entry_price * LOT_SIZE * (1.0 + buy_fee_pct)
    per_slot_budget = capital_idr / max(1, num_slots)
    if cost_per_lot > per_slot_budget:
        return LotSizingResult(0, 0, cost_per_lot, 0.0, 0.0, False)

    max_lots_by_budget = int(per_slot_budget // cost_per_lot)

    risk_per_share = max(0.0, entry_price - stop_price) + entry_price * (buy_fee_pct + sell_fee_pct)
    risk_per_lot = risk_per_share * LOT_SIZE
    max_risk_idr = capital_idr * max_risk_per_trade_pct

    if risk_per_lot > 0 and max_risk_idr > 0:
        max_lots_by_risk = max(1, int(max_risk_idr // risk_per_lot))
        lots = min(max_lots_by_budget, max_lots_by_risk)
    else:
        lots = max_lots_by_budget

    lots = max(1, lots)
    shares = lots * LOT_SIZE
    gross_cost = entry_price * shares
    fee_drag = gross_cost * (buy_fee_pct + sell_fee_pct)
    est_cost = gross_cost * (1.0 + buy_fee_pct)
    max_loss = max(0.0, (entry_price - stop_price) * shares) + fee_drag
    return LotSizingResult(
        lots=lots,
        shares=shares,
        estimated_cost_idr=round(est_cost, 2),
        max_loss_idr=round(max_loss, 2),
        fee_drag_idr=round(fee_drag, 2),
        affordable=True,
    )
