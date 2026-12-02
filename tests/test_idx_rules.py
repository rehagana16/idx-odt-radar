from datetime import date

from idx_odt_radar.market.idx_rules import (
    add_ticks,
    calculate_lot_sizing,
    ceil_to_tick,
    floor_to_tick,
    price_limits,
    price_tick,
)


def test_rule_ii_a_price_ticks_and_cross_band_stepping():
    assert price_tick(150) == 1
    assert price_tick(200) == 2
    assert price_tick(500) == 5
    assert price_tick(2000) == 10
    assert price_tick(5000) == 25

    # Stepping across Rp 200 and Rp 500 boundaries
    assert add_ticks(199, 1) == 200.0
    assert add_ticks(200, 1) == 202.0
    assert add_ticks(200, -1) == 199.0
    assert add_ticks(500, -1) == 498.0
    assert add_ticks(500, 1) == 505.0
    assert floor_to_tick(503) == 500.0
    assert ceil_to_tick(503) == 505.0


def test_kep_00136_ara_arb_asymmetric_vs_symmetric_and_override():
    # Phase 1 asymmetric (15% ARB, 25% ARA for Rp 201..5000)
    arb_2026, ara_2026 = price_limits(1000.0, date(2026, 12, 2))
    assert arb_2026 == 850.0
    assert ara_2026 == 1250.0

    # Symmetric from 2027-01-01 (25% ARB, 25% ARA)
    arb_2027, ara_2027 = price_limits(1000.0, date(2027, 1, 4))
    assert arb_2027 == 750.0
    assert ara_2027 == 1250.0

    # Emergency 7% ARB override
    arb_ovr, ara_ovr = price_limits(1000.0, date(2026, 12, 2), arb_override_pct=0.07)
    assert arb_ovr == 930.0
    assert ara_ovr == 1250.0


def test_micro_budget_lot_sizing_enforces_1_lot_affordability():
    # Rp 1,500,000 split across 3 slots = Rp 500,000/slot
    # Rp 9,850 stock costs Rp 985,000+ for 1 lot -> unaffordable
    expensive = calculate_lot_sizing(1_500_000, 9850.0, 9500.0, num_slots=3)
    assert not expensive.affordable
    assert expensive.lots == 0

    # Rp 1,650 stock costs ~Rp 165,248/lot -> affordable
    ok = calculate_lot_sizing(1_500_000, 1650.0, 1590.0, num_slots=3, max_risk_per_trade_pct=0.04)
    assert ok.affordable
    assert ok.lots >= 1
    assert ok.estimated_cost_idr <= 500_000
    assert ok.fee_drag_idr > 0
