from datetime import date, datetime, time

from idx_odt_radar.config import Settings
from idx_odt_radar.engines.arena import run_arena
from idx_odt_radar.engines.gemini_overlay import (
    GeminiArenaResponse,
    GeminiSelectedPick,
    GeminiVetoedTicker,
)
from idx_odt_radar.features.engineering import compute_stock_features
from idx_odt_radar.market.calendar import WIB
from idx_odt_radar.providers.macro import build_macro_snapshot
from idx_odt_radar.sample_loader import generate_sample_bundle


def test_multi_engine_arena_quant_ml_and_gemini_veto(tmp_path):
    settings = Settings(project_root=tmp_path, gemini_api_key="test-key")
    bundle = generate_sample_bundle()
    trade_date = bundle["trade_date"]

    features = []
    clean_universe = []
    for stock in bundle["universe"]:
        if stock.is_fca or stock.symbol in ("BBCA", "FCAP"):
            continue
        bars = [b for b in bundle["daily_bars"][stock.symbol] if b.date < trade_date]
        b5 = [b for b in bundle["intraday_5m"][stock.symbol] if b.timestamp.date() < trade_date]
        feat = compute_stock_features(
            stock,
            bars,
            ihsg_bars=[b for b in bundle["ihsg_bars"] if b.date < trade_date],
            intraday_5m=b5,
            macro=bundle["macro"],
            news_items=bundle["news_items"],
            trade_date=trade_date,
        )
        assert feat is not None
        features.append(feat)
        clean_universe.append(stock)

    # Confirm GOTO UMA risk flag detected from sample RSS XML
    goto_feat = next(f for f in features if f.symbol == "GOTO")
    assert "UMA_WARNING" in goto_feat.news_risk_flags

    # Mock Gemini caller that selects ANTM & MEDC and vetoes GOTO
    def fake_gemini(_key, _model, _prompt) -> GeminiArenaResponse:
        return GeminiArenaResponse(
            call_cash_mode=False,
            market_summary="Gold and oil tailwinds support ANTM and MEDC breakouts.",
            selected=[
                GeminiSelectedPick(
                    symbol="ANTM",
                    tier="PRIMARY",
                    conviction=88.0,
                    catalyst_tag="COMMODITY_TAILWIND",
                    thesis="Gold rally + strong prior-day close location and news catalyst.",
                    invalidation="Break below stop loss or unfillable gap above entry.",
                ),
                GeminiSelectedPick(
                    symbol="MEDC",
                    tier="PRIMARY",
                    conviction=82.0,
                    catalyst_tag="OIL_BREAKOUT",
                    thesis="Brent surge aligns with volume breakout.",
                    invalidation="SL break.",
                ),
            ],
            vetoed=[GeminiVetoedTicker(symbol="GOTO", reason="UMA warning from IDX")],
        )

    out = run_arena(
        features,
        clean_universe,
        {s: [b for b in bars if b.date < trade_date] for s, bars in bundle["daily_bars"].items()},
        [b for b in bundle["ihsg_bars"] if b.date < trade_date],
        bundle["macro"],
        bundle["news_items"],
        trade_date,
        settings,
        gemini_caller=fake_gemini,
    )

    assert out.active_engine == "gemini_ai_v1"
    assert not out.cash_mode
    assert len(out.picks_by_engine["quant_breakout_v1"]) >= 1
    assert len(out.picks_by_engine["quant_squeeze_v1"]) >= 1
    assert len(out.picks_by_engine["ensemble_v1"]) >= 1
    assert len(out.picks_by_engine["gemini_ai_v1"]) == 2
    assert all(p.symbol != "GOTO" for p in out.picks_by_engine["gemini_ai_v1"])
    assert any(v["symbol"] == "GOTO" for v in out.vetoed)


def test_crash_cash_macro_triggers_shadow_cash_tier(tmp_path):
    settings = Settings(project_root=tmp_path, gemini_api_key=None)
    bundle = generate_sample_bundle()
    trade_date = bundle["trade_date"]

    crash_macro = build_macro_snapshot(
        {"EIDO": -3.8, "SP500": -2.9, "VIX": 28.0, "USDIDR": 1.4, "IHSG": -2.1},
        observed_at=datetime.combine(trade_date, time(8, 0), tzinfo=WIB),
    )
    assert crash_macro.regime == "CRASH_CASH"

    features = []
    clean_universe = []
    for stock in bundle["universe"]:
        if stock.is_fca or stock.symbol in ("BBCA", "FCAP"):
            continue
        bars = [b for b in bundle["daily_bars"][stock.symbol] if b.date < trade_date]
        feat = compute_stock_features(
            stock, bars, macro=crash_macro, trade_date=trade_date
        )
        if feat is not None:
            features.append(feat)
            clean_universe.append(stock)

    out = run_arena(
        features,
        clean_universe,
        {s: [b for b in bars if b.date < trade_date] for s, bars in bundle["daily_bars"].items()},
        [b for b in bundle["ihsg_bars"] if b.date < trade_date],
        crash_macro,
        [],
        trade_date,
        settings,
        disable_ai=True,
    )

    assert out.cash_mode is True
    assert out.active_engine == "ensemble_v1"
    assert len(out.picks_by_engine["ensemble_v1"]) >= 1
    assert all(p.tier == "SHADOW_CASH" for p in out.picks_by_engine["ensemble_v1"])
