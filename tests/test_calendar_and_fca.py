from datetime import date, datetime, time

from idx_odt_radar.market.calendar import (
    WIB,
    classify_evidence_tier,
    is_pre_open_window,
    is_trading_day,
    max_closed_trade_date,
    resolve_target_trade_date,
)
from idx_odt_radar.models import IntradayBar
from idx_odt_radar.providers.idx_universe import (
    detect_fca_by_intraday_pattern,
    parse_idx_stock_list_html,
)


def test_evidence_tier_enforces_0845_wib_cutoff():
    d = date(2026, 12, 2)
    assert classify_evidence_tier(d, datetime(2026, 12, 2, 8, 0, tzinfo=WIB)) == "LIVE_VALID"
    assert classify_evidence_tier(d, datetime(2026, 12, 2, 8, 44, 59, tzinfo=WIB)) == "LIVE_VALID"
    assert classify_evidence_tier(d, datetime(2026, 12, 2, 8, 45, 0, tzinfo=WIB)) == "LATE_AFTER_OPEN"
    assert classify_evidence_tier(d, datetime(2026, 12, 2, 10, 0, tzinfo=WIB)) == "LATE_AFTER_OPEN"
    assert classify_evidence_tier(d, datetime(2026, 12, 2, 8, 0, tzinfo=WIB), is_sample=True) == "SAMPLE"


def test_target_trade_date_skips_weekends_and_holidays():
    holidays = frozenset({date(2026, 12, 25)})
    assert not is_trading_day(date(2026, 12, 25), holidays)
    # After 16:15 WIB on Dec 24 (Thu), next trading day skips Dec 25 holiday + weekend -> Mon Dec 28
    target = resolve_target_trade_date(datetime(2026, 12, 24, 17, 0, tzinfo=WIB), holidays)
    assert target == date(2026, 12, 28)


def test_pre_open_window_and_max_closed_trade_date():
    holidays = frozenset({date(2026, 12, 25)})
    assert is_pre_open_window(datetime(2026, 12, 4, 7, 45, tzinfo=WIB), holidays) is True
    assert is_pre_open_window(datetime(2026, 12, 4, 4, 59, tzinfo=WIB), holidays) is False
    assert is_pre_open_window(datetime(2026, 12, 4, 8, 45, tzinfo=WIB), holidays) is False
    assert is_pre_open_window(datetime(2026, 12, 4, 20, 27, tzinfo=WIB), holidays) is False
    assert is_pre_open_window(datetime(2026, 12, 5, 7, 45, tzinfo=WIB), holidays) is False  # Saturday
    assert is_pre_open_window(datetime(2026, 12, 25, 7, 45, tzinfo=WIB), holidays) is False  # Holiday

    assert max_closed_trade_date(datetime(2026, 12, 4, 16, 14, tzinfo=WIB)) == date(2026, 12, 3)
    assert max_closed_trade_date(datetime(2026, 12, 4, 16, 15, tzinfo=WIB)) == date(2026, 12, 4)
    assert max_closed_trade_date(datetime(2026, 12, 5, 1, 20, tzinfo=WIB)) == date(2026, 12, 4)


def test_dual_layer_fca_detection_board_and_intraday_signature():
    sample_html = (
        '{Code:"ANTM",Name:"Aneka Tambang Tbk",ListingBoard:"Utama"}'
        '{Code:"XBAD",Name:"Bad Corp Tbk",ListingBoard:"Pemantauan Khusus"}'
    )
    stocks = parse_idx_stock_list_html(sample_html, {"ANTM": "GOLD_METALS"}, frozenset())
    by_sym = {s.symbol: s for s in stocks}
    assert by_sym["ANTM"].is_fca is False
    assert by_sym["XBAD"].is_fca is True

    # Periodic call-auction 5m signature (only 5 clearing slots/day across 2 days)
    fca_bars = []
    for d in (date(2026, 11, 30), date(2026, 12, 1)):
        for t in (time(9, 55), time(10, 55), time(11, 55), time(14, 55), time(15, 55)):
            fca_bars.append(IntradayBar("FCAP", datetime.combine(d, t, tzinfo=WIB), 200, 210, 200, 210, 50000))
    is_fca, reason = detect_fca_by_intraday_pattern(fca_bars)
    assert is_fca is True
    assert "call-auction" in reason

    # Continuous regular-board 5m bars must NOT trigger FCA
    reg_bars = []
    for d in (date(2026, 11, 30), date(2026, 12, 1)):
        for minute in range(0, 60, 5):
            reg_bars.append(IntradayBar("ANTM", datetime.combine(d, time(9, minute), tzinfo=WIB), 1600, 1610, 1595, 1605, 100000))
            reg_bars.append(IntradayBar("ANTM", datetime.combine(d, time(10, minute), tzinfo=WIB), 1605, 1620, 1600, 1615, 100000))
    is_fca_reg, _ = detect_fca_by_intraday_pattern(reg_bars)
    assert is_fca_reg is False
