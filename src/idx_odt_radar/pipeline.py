"""Top-level orchestration pipelines: 08:00 WIB morning scan, 16:30 WIB EOD grading, and backtest."""

from __future__ import annotations

from datetime import date, datetime, time
from typing import Any, Optional

from idx_odt_radar.backtest.runner import run_walk_forward_backtest
from idx_odt_radar.config import Settings
from idx_odt_radar.engines.arena import ArenaOutput, run_arena
from idx_odt_radar.features.engineering import compute_stock_features
from idx_odt_radar.grading.replay import (
    compute_ihsg_intraday_return_pct,
    grade_pick_with_5m_bars,
    grade_pick_with_daily_bar,
)
from idx_odt_radar.ledger.store import LedgerStore
from idx_odt_radar.market.calendar import (
    WIB,
    load_holidays,
    max_closed_trade_date,
    now_wib,
    resolve_target_trade_date,
)
from idx_odt_radar.models import DailyBar, IntradayBar, StockFeatureRow, StockInfo
from idx_odt_radar.providers.broker_flow import load_latest_broker_flows
from idx_odt_radar.providers.cache import FileCache
from idx_odt_radar.providers.idx_universe import (
    IdxUniverseProvider,
    detect_fca_by_intraday_pattern,
)
from idx_odt_radar.providers.macro import MacroProvider
from idx_odt_radar.providers.news import NewsProvider
from idx_odt_radar.providers.yahoo import YahooChartProvider
from idx_odt_radar.sample_loader import generate_sample_bundle


def run_morning_brief(
    settings: Settings,
    *,
    sample: bool = False,
    disable_ai: bool = False,
    force_refresh: bool = False,
    sealed_at_wib: datetime | None = None,
) -> dict[str, Any]:
    """Execute full 08:00 WIB pre-open scan across all engines and seal into SQLite ledger."""
    store = LedgerStore(settings.resolved_db_path)

    if sample:
        bundle = generate_sample_bundle()
        trade_date: date = bundle["trade_date"]
        universe: list[StockInfo] = bundle["universe"]
        daily_bars_all: dict[str, list[DailyBar]] = {
            sym: [b for b in bars if b.date < trade_date]
            for sym, bars in bundle["daily_bars"].items()
        }
        ihsg_bars: list[DailyBar] = [b for b in bundle["ihsg_bars"] if b.date < trade_date]
        intraday_5m_all: dict[str, list[IntradayBar]] = {
            sym: [b for b in bars if b.timestamp.date() < trade_date]
            for sym, bars in bundle["intraday_5m"].items()
        }
        macro = bundle["macro"]
        news_items = bundle["news_items"]
        seal_ts = sealed_at_wib or datetime.combine(trade_date, time(8, 0), tzinfo=WIB)
    else:
        holidays = load_holidays(settings.resolved_data_dir)
        seal_ts = sealed_at_wib or now_wib()
        trade_date = resolve_target_trade_date(seal_ts, holidays)

        cache = FileCache(settings.resolved_cache_dir)
        idx_provider = IdxUniverseProvider(cache, data_dir=settings.resolved_data_dir)
        yahoo = YahooChartProvider(
            cache,
            max_workers=settings.yahoo_max_workers,
            timeout_seconds=settings.yahoo_timeout_seconds,
        )
        macro_provider = MacroProvider(yahoo)
        news_provider = NewsProvider(cache)

        raw_universe = idx_provider.fetch_universe(prioritize_known_liquid=True)
        # Filter board-flagged FCA immediately and cap scan size to top liquid/mapped names
        universe = [s for s in raw_universe if not s.is_fca][: settings.max_universe_candidates]
        symbol_to_ticker = {s.symbol: s.yahoo_ticker for s in universe}
        symbol_to_ticker["IHSG"] = "^JKSE"

        daily_bars_all = yahoo.fetch_daily(
            symbol_to_ticker,
            range_value="1y",
            cutoff_before_date=trade_date,
            force_refresh=force_refresh,
        )
        ihsg_bars = daily_bars_all.pop("IHSG", [])
        macro = macro_provider.fetch_snapshot(force_refresh=force_refresh)
        news_items = news_provider.fetch_recent_news(
            [s.symbol for s in universe],
            force_refresh=force_refresh,
        )
        intraday_5m_all = {}

    # Pass 1: Price (Rp 50..5000), liquidity (>= Rp 5B/day), and board-FCA pre-filter
    pre_eligible: list[tuple[StockInfo, list[DailyBar], float]] = []
    excluded_counts = {"fca_board": 0, "fca_intraday": 0, "price_cap": 0, "illiquid": 0, "short_history": 0}

    for stock in universe:
        if stock.is_fca:
            excluded_counts["fca_board"] += 1
            continue
        bars = daily_bars_all.get(stock.symbol, [])
        if len(bars) < 25:
            excluded_counts["short_history"] += 1
            continue
        last_close = bars[-1].close
        if not (settings.min_price_idr <= last_close <= settings.max_price_idr):
            excluded_counts["price_cap"] += 1
            continue
        avg_turnover = sum(b.close * b.volume for b in bars[-20:]) / 20.0
        if avg_turnover < settings.min_turnover_idr:
            excluded_counts["illiquid"] += 1
            continue
        pre_eligible.append((stock, bars, avg_turnover))

    # Fetch 5m intraday history for top liquid/active pre-eligible stocks (live mode)
    if not sample and pre_eligible:
        top_for_5m = sorted(pre_eligible, key=lambda item: item[2], reverse=True)[:50]
        cache = FileCache(settings.resolved_cache_dir)
        yahoo = YahooChartProvider(
            cache,
            max_workers=settings.yahoo_max_workers,
            timeout_seconds=settings.yahoo_timeout_seconds,
        )
        fetched_5m = yahoo.fetch_intraday_5m(
            {s.symbol: s.yahoo_ticker for s, _, _ in top_for_5m},
            range_value="5d",
            force_refresh=force_refresh,
        )
        for sym, b5 in fetched_5m.items():
            intraday_5m_all[sym] = [b for b in b5 if b.timestamp.date() < trade_date]

    # Load optional EOD broker summaries for prior session
    latest_bar_date = max((bars[-1].date for _, bars, _ in pre_eligible), default=trade_date)
    broker_flows = load_latest_broker_flows(
        settings.resolved_broker_summary_dir,
        [s.symbol for s, _, _ in pre_eligible],
        latest_bar_date,
    )

    # Pass 2: Layer-2 FCA 5m call-auction signature exclusion + full 35-feature build
    features: list[StockFeatureRow] = []
    fca_detected_symbols: list[str] = []
    clean_universe: list[StockInfo] = []

    for stock, bars, _avg_turnover in pre_eligible:
        bars_5m = intraday_5m_all.get(stock.symbol, [])
        is_fca_sig, _reason = detect_fca_by_intraday_pattern(bars_5m)
        if is_fca_sig:
            excluded_counts["fca_intraday"] += 1
            fca_detected_symbols.append(stock.symbol)
            continue

        clean_universe.append(stock)
        feat = compute_stock_features(
            stock,
            bars,
            ihsg_bars=ihsg_bars,
            intraday_5m=bars_5m,
            macro=macro,
            broker_flow=broker_flows.get(stock.symbol),
            news_items=news_items,
            trade_date=trade_date,
        )
        if feat is not None:
            features.append(feat)

    arena: ArenaOutput = run_arena(
        features,
        clean_universe,
        daily_bars_all,
        ihsg_bars,
        macro,
        news_items,
        trade_date,
        settings,
        disable_ai=disable_ai,
    )

    data_health = {
        "scanned_universe": len(universe),
        "eligible_stocks": len(features),
        "excluded": excluded_counts,
        "fca_intraday_caught": fca_detected_symbols,
        "news_items_fetched": len(news_items),
        "broker_flows_loaded": len(broker_flows),
        "mode": "SAMPLE" if sample else "LIVE",
    }

    run_id, evidence_tier, digest, created_new = store.seal_morning_run(
        arena,
        capital_idr=settings.capital_idr,
        sealed_at_wib=seal_ts,
        is_sample=sample,
        data_health=data_health,
    )

    run_detail = store.get_run_detail(run_id)
    assert run_detail is not None
    run_detail["created_new"] = created_new
    run_detail["seal_digest_short"] = digest[:12]
    run_detail["evidence_tier"] = evidence_tier
    return run_detail


def run_eod_grading(
    settings: Settings,
    *,
    trade_date: date | None = None,
    sample: bool = False,
    force_refresh: bool = True,
) -> dict[str, Any]:
    """Replay 5m intraday bars chronologically for ungraded runs and save honest EOD grades."""
    store = LedgerStore(settings.resolved_db_path)

    if sample:
        bundle = generate_sample_bundle()
        target_date = trade_date or bundle["trade_date"]
        runs = store.get_ungraded_runs_for_date(target_date)
        if not runs:
            return {"runs_graded": 0, "picks_graded": 0, "message": "No sample run found to grade."}
        intraday_map: dict[str, list[IntradayBar]] = bundle["intraday_5m"]
        daily_map: dict[str, list[DailyBar]] = bundle["daily_bars"]
        ihsg_5m = bundle["ihsg_5m"]
        ihsg_daily = bundle["ihsg_bars"]
    else:
        max_closed = max_closed_trade_date(now_wib()) if trade_date is None else None
        runs = store.get_ungraded_runs_for_date(trade_date, max_trade_date=max_closed)
        if not runs:
            return {"runs_graded": 0, "picks_graded": 0, "message": "No ungraded runs pending."}

        all_symbols = sorted(
            {p["symbol"] for r in runs for p in r["all_picks"]}
        )
        sym_to_ticker = {sym: f"{sym}.JK" for sym in all_symbols}
        sym_to_ticker["IHSG"] = "^JKSE"

        cache = FileCache(settings.resolved_cache_dir)
        yahoo = YahooChartProvider(
            cache,
            max_workers=settings.yahoo_max_workers,
            timeout_seconds=settings.yahoo_timeout_seconds,
        )
        intraday_map = yahoo.fetch_intraday_5m(
            sym_to_ticker, range_value="5d", force_refresh=force_refresh
        )
        daily_map = yahoo.fetch_daily(
            sym_to_ticker, range_value="1mo", force_refresh=force_refresh
        )
        ihsg_5m = intraday_map.get("IHSG", [])
        ihsg_daily = daily_map.get("IHSG", [])

    total_written = 0
    for run in runs:
        run_date = date.fromisoformat(run["trade_date"])
        ihsg_ret = compute_ihsg_intraday_return_pct(ihsg_5m, run_date, ihsg_daily)
        outcomes = []
        for pick in run["all_picks"]:
            sym = pick["symbol"]
            sym_5m = [b for b in intraday_map.get(sym, []) if b.timestamp.date() == run_date]
            if sym_5m:
                out = grade_pick_with_5m_bars(
                    pick,
                    sym_5m,
                    run_date,
                    settings,
                    ihsg_intraday_return_pct=ihsg_ret,
                )
            else:
                day_bar = next(
                    (b for b in daily_map.get(sym, []) if b.date == run_date),
                    None,
                )
                out = grade_pick_with_daily_bar(
                    pick,
                    day_bar,
                    run_date,
                    settings,
                    ihsg_intraday_return_pct=ihsg_ret,
                )
            outcomes.append(out)
        total_written += store.save_grades(outcomes)

    return {
        "runs_graded": len(runs),
        "picks_graded": total_written,
        "trade_dates": sorted({r["trade_date"] for r in runs}),
    }


def run_backtest_job(
    settings: Settings,
    *,
    lookback_days: int = 30,
    mode: str = "intraday_5m",
    sample: bool = False,
) -> dict[str, Any]:
    """Run walk-forward historical backtest and store report in SQLite."""
    store = LedgerStore(settings.resolved_db_path)

    if sample:
        bundle = generate_sample_bundle()
        universe = bundle["universe"]
        daily_bars = bundle["daily_bars"]
        ihsg_bars = bundle["ihsg_bars"]
        intraday_5m = bundle["intraday_5m"] if mode == "intraday_5m" else {}
        ihsg_5m = bundle["ihsg_5m"] if mode == "intraday_5m" else []
    else:
        cache = FileCache(settings.resolved_cache_dir)
        idx_provider = IdxUniverseProvider(cache, data_dir=settings.resolved_data_dir)
        yahoo = YahooChartProvider(
            cache,
            max_workers=settings.yahoo_max_workers,
            timeout_seconds=settings.yahoo_timeout_seconds,
        )
        universe = [s for s in idx_provider.fetch_universe(prioritize_known_liquid=True) if not s.is_fca][:80]
        sym_to_ticker = {s.symbol: s.yahoo_ticker for s in universe}
        sym_to_ticker["IHSG"] = "^JKSE"

        daily_bars = yahoo.fetch_daily(sym_to_ticker, range_value="1y")
        ihsg_bars = daily_bars.pop("IHSG", [])

        intraday_5m = {}
        ihsg_5m = []
        if mode == "intraday_5m":
            intraday_5m = yahoo.fetch_intraday_5m(sym_to_ticker, range_value="60d")
            ihsg_5m = intraday_5m.pop("IHSG", [])

    summary = run_walk_forward_backtest(
        universe,
        daily_bars,
        ihsg_bars,
        settings,
        intraday_5m=intraday_5m,
        ihsg_5m=ihsg_5m,
        lookback_days=lookback_days,
    )

    if summary.get("sessions_tested", 0) > 0:
        bt_id = store.save_backtest(
            mode="SAMPLE_" + mode if sample else mode,
            start_date=summary["start_date"],
            end_date=summary["end_date"],
            summary=summary,
        )
        summary["backtest_id"] = bt_id

    return summary
