"""Purged walk-forward historical backtester with 5m intraday or daily conservative replay."""

from __future__ import annotations

from collections import defaultdict
from datetime import date, datetime
from typing import Any

from idx_odt_radar.config import Settings
from idx_odt_radar.engines.arena import build_ensemble_picks
from idx_odt_radar.engines.ml_ranker import run_ml_ranker
from idx_odt_radar.engines.quant_strategies import (
    run_quant_breakout,
    run_quant_macro,
    run_quant_reversion,
    run_quant_squeeze,
)
from idx_odt_radar.features.engineering import compute_stock_features
from idx_odt_radar.grading.replay import (
    compute_ihsg_intraday_return_pct,
    grade_pick_with_5m_bars,
    grade_pick_with_daily_bar,
)
from idx_odt_radar.market.calendar import WIB
from idx_odt_radar.models import DailyBar, EnginePick, IntradayBar, MacroSnapshot, StockInfo


def run_walk_forward_backtest(
    universe: list[StockInfo],
    daily_bars: dict[str, list[DailyBar]],
    ihsg_bars: list[DailyBar],
    settings: Settings,
    *,
    intraday_5m: dict[str, list[IntradayBar]] | None = None,
    ihsg_5m: list[IntradayBar] | None = None,
    lookback_days: int = 30,
    include_ml: bool = True,
) -> dict[str, Any]:
    """Simulate day-by-day pre-open scans and EOD replay grading with zero future leakage."""
    all_dates = sorted({b.date for bars in daily_bars.values() for b in bars})
    if len(all_dates) < 30:
        return {
            "error": "Insufficient daily bar history for walk-forward backtest (need >= 30 sessions).",
            "sessions_tested": 0,
            "engines": [],
            "equity_curves": {},
        }

    eval_dates = all_dates[-min(lookback_days, len(all_dates) - 26) :]
    bars_by_sym_date: dict[str, dict[date, DailyBar]] = {
        sym: {b.date: b for b in bars} for sym, bars in daily_bars.items()
    }
    intraday_5m = intraday_5m or {}
    ihsg_5m = ihsg_5m or []

    engine_outcomes: dict[str, list[dict[str, Any]]] = defaultdict(list)
    ml_retrain_step = 5  # Retrain ML every 5 sessions during walk-forward for speed
    cached_ml_ok = include_ml

    for step_idx, sim_date in enumerate(eval_dates):
        ihsg_hist = [b for b in ihsg_bars if b.date < sim_date]
        ihsg_prev_ret = None
        if len(ihsg_hist) >= 2 and ihsg_hist[-2].close > 0:
            ihsg_prev_ret = round(
                ((ihsg_hist[-1].close - ihsg_hist[-2].close) / ihsg_hist[-2].close) * 100.0, 2
            )

        macro = MacroSnapshot(
            observed_at_wib=datetime.combine(sim_date, datetime.min.time(), tzinfo=WIB),
            regime="NEUTRAL",
            regime_reason="Historical walk-forward neutral macro baseline",
            ihsg_prev_ret_pct=ihsg_prev_ret,
            sector_tailwinds={},
        )

        features = []
        for stock in universe:
            if stock.is_fca:
                continue
            hist = [b for b in daily_bars.get(stock.symbol, []) if b.date < sim_date]
            if len(hist) < 25:
                continue
            last_close = hist[-1].close
            if not (settings.min_price_idr <= last_close <= settings.max_price_idr):
                continue
            sym_5m_hist = [
                b for b in intraday_5m.get(stock.symbol, []) if b.timestamp.date() < sim_date
            ]
            feat = compute_stock_features(
                stock,
                hist,
                ihsg_bars=ihsg_hist,
                intraday_5m=sym_5m_hist,
                macro=macro,
                trade_date=sim_date,
            )
            if feat is None or feat.avg_turnover_20d < settings.min_turnover_idr:
                continue
            features.append(feat)

        if not features:
            continue

        feat_by_sym = {f.symbol: f for f in features}
        picks_by_engine: dict[str, list[EnginePick]] = {
            "quant_breakout_v1": run_quant_breakout(features, macro, sim_date, settings),
            "quant_squeeze_v1": run_quant_squeeze(features, macro, sim_date, settings),
            "quant_reversion_v1": run_quant_reversion(features, macro, sim_date, settings),
            "quant_macro_v1": run_quant_macro(features, macro, sim_date, settings),
        }

        if cached_ml_ok and (step_idx % ml_retrain_step == 0):
            ml_picks, _ = run_ml_ranker(
                features, universe, daily_bars, ihsg_bars, macro, sim_date, settings
            )
            picks_by_engine["ml_lgbm_v1"] = ml_picks

        picks_by_engine["ensemble_v1"] = build_ensemble_picks(
            picks_by_engine, feat_by_sym, sim_date, settings, cash_mode=False
        )

        ihsg_day_ret = compute_ihsg_intraday_return_pct(ihsg_5m, sim_date, ihsg_bars)

        # Grade primary picks for each engine on sim_date
        fake_pick_id = 1
        for engine_name, picks in picks_by_engine.items():
            for p in picks:
                if p.tier != "PRIMARY":
                    continue
                pick_dict = {
                    "pick_id": fake_pick_id,
                    "symbol": p.symbol,
                    "engine_name": engine_name,
                    "entry_low": p.plan.entry_low,
                    "entry_high": p.plan.entry_high,
                    "stop_loss": p.plan.stop_loss,
                    "tp1": p.plan.tp1,
                    "tp2": p.plan.tp2,
                    "lots": p.plan.lots,
                    "rationale": {"reference_close": p.plan.reference_close},
                }
                fake_pick_id += 1

                sym_5m_today = [
                    b for b in intraday_5m.get(p.symbol, []) if b.timestamp.date() == sim_date
                ]
                if sym_5m_today:
                    grade = grade_pick_with_5m_bars(
                        pick_dict,
                        sym_5m_today,
                        sim_date,
                        settings,
                        ihsg_intraday_return_pct=ihsg_day_ret,
                    )
                else:
                    day_bar = bars_by_sym_date.get(p.symbol, {}).get(sim_date)
                    grade = grade_pick_with_daily_bar(
                        pick_dict,
                        day_bar,
                        sim_date,
                        settings,
                        ihsg_intraday_return_pct=ihsg_day_ret,
                    )
                if grade.status != "NO_DATA":
                    engine_outcomes[engine_name].append(
                        {
                            "trade_date": sim_date.isoformat(),
                            "symbol": p.symbol,
                            "status": grade.status,
                            "data_source": grade.data_source,
                            "net_return_pct": grade.net_return_pct,
                            "net_pnl_idr": grade.net_pnl_idr,
                            "same_bar_conflict": grade.same_bar_conflict,
                        }
                    )

    summaries: list[dict[str, Any]] = []
    equity_curves: dict[str, list[dict[str, Any]]] = {}

    for engine_name, rows in sorted(engine_outcomes.items()):
        total = len(rows)
        filled = [r for r in rows if r["status"] not in ("MISSED_GAP_UP", "MISSED_NO_TOUCH")]
        n_filled = len(filled)
        wins = [r for r in filled if r["net_pnl_idr"] > 0]
        losses = [r for r in filled if r["net_pnl_idr"] <= 0]
        gross_win = sum(r["net_pnl_idr"] for r in wins)
        gross_loss = abs(sum(r["net_pnl_idr"] for r in losses))
        pf = round(gross_win / gross_loss, 2) if gross_loss > 0 else (99.0 if gross_win > 0 else 0.0)

        daily_pnl: dict[str, float] = defaultdict(float)
        for r in filled:
            daily_pnl[r["trade_date"]] += r["net_pnl_idr"]

        eq = float(settings.capital_idr)
        peak = eq
        max_dd = 0.0
        curve: list[dict[str, Any]] = []
        for d_str in sorted(daily_pnl):
            eq += daily_pnl[d_str]
            peak = max(peak, eq)
            dd = ((peak - eq) / peak) * 100.0 if peak > 0 else 0.0
            max_dd = max(max_dd, dd)
            curve.append({"date": d_str, "equity_idr": round(eq, 2), "daily_pnl_idr": round(daily_pnl[d_str], 2)})

        equity_curves[engine_name] = curve
        summaries.append(
            {
                "engine": engine_name,
                "total_picks": total,
                "filled_picks": n_filled,
                "fill_rate_pct": round((n_filled / total) * 100.0, 1) if total else 0.0,
                "wins": len(wins),
                "losses": len(losses),
                "win_rate_pct": round((len(wins) / n_filled) * 100.0, 1) if n_filled else 0.0,
                "avg_net_return_pct": round(sum(r["net_return_pct"] for r in filled) / n_filled, 2) if n_filled else 0.0,
                "profit_factor": pf,
                "cumulative_pnl_idr": round(sum(r["net_pnl_idr"] for r in filled), 2),
                "max_drawdown_pct": round(max_dd, 2),
                "intraday_5m_pct": round(
                    (sum(1 for r in rows if r["data_source"] == "5M_INTRADAY") / total) * 100.0, 1
                )
                if total
                else 0.0,
            }
        )

    summaries.sort(key=lambda r: (r["cumulative_pnl_idr"], r["win_rate_pct"]), reverse=True)
    return {
        "start_date": eval_dates[0].isoformat(),
        "end_date": eval_dates[-1].isoformat(),
        "sessions_tested": len(eval_dates),
        "starting_capital_idr": settings.capital_idr,
        "engines": summaries,
        "equity_curves": equity_curves,
    }
