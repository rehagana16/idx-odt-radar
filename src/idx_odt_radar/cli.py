"""Command-line interface for IDX ODT Radar."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date

import uvicorn

from idx_odt_radar.config import load_settings
from idx_odt_radar.ledger.store import LedgerStore
from idx_odt_radar.pipeline import run_backtest_job, run_eod_grading, run_morning_brief


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="idx-odt",
        description="IDX ODT Radar: 08:00 WIB high-risk one-day-trade prediction & accuracy verification engine.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_morning = sub.add_parser("morning", help="Run 08:00 WIB pre-open scan and seal into SQLite ledger.")
    p_morning.add_argument("--sample", action="store_true", help="Run completely offline using sample fixtures.")
    p_morning.add_argument("--no-ai", action="store_true", help="Skip Gemini AI overlay.")
    p_morning.add_argument("--refresh", action="store_true", help="Bypass local cache TTLs.")
    p_morning.add_argument("--skip-holidays", action="store_true", help="Exit cleanly if today (WIB) is a non-trading day.")
    p_morning.add_argument(
        "--skip-if-sealed",
        action="store_true",
        help="Exit cleanly if the target trade date already has a LIVE_VALID sealed run.",
    )
    p_morning.add_argument(
        "--only-pre-open",
        action="store_true",
        help="Exit cleanly if current WIB time is outside today's 05:00-08:45 WIB pre-open window.",
    )
    p_morning.add_argument("--json", action="store_true", help="Print full JSON output.")

    p_grade = sub.add_parser("grade", help="Replay 5m intraday bars and grade pending runs.")
    p_grade.add_argument("--date", type=str, default=None, help="Target trade date YYYY-MM-DD.")
    p_grade.add_argument("--sample", action="store_true", help="Grade offline sample run.")
    p_grade.add_argument("--skip-holidays", action="store_true", help="Exit cleanly if today (WIB) is a non-trading day.")

    p_bt = sub.add_parser("backtest", help="Run purged walk-forward historical backtest.")
    p_bt.add_argument("--days", type=int, default=30, help="Number of historical sessions to test.")
    p_bt.add_argument("--mode", choices=["intraday_5m", "daily"], default="intraday_5m")
    p_bt.add_argument("--sample", action="store_true", help="Run backtest on offline sample dataset.")

    p_arena = sub.add_parser("arena", help="Print Multi-Engine Accuracy Arena scoreboard.")
    p_arena.add_argument("--include-sample", action="store_true", help="Include SAMPLE runs.")
    p_arena.add_argument("--include-late", action="store_true", help="Include LATE_AFTER_OPEN runs.")

    p_serve = sub.add_parser("serve", help="Start FastAPI web dashboard and WIB scheduler.")
    p_serve.add_argument("--host", type=str, default=None)
    p_serve.add_argument("--port", type=int, default=None, help="Port to bind (default 8030).")
    p_serve.add_argument("--no-scheduler", action="store_true", help="Disable automatic 08:00/16:30 WIB scheduler.")

    p_export = sub.add_parser("export-static", help="Export static dashboard + JSON payloads for GitHub Pages.")
    p_export.add_argument("--output", type=str, default="site", help="Output directory (default: site).")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    settings = load_settings()

    if args.command == "morning":
        if (args.skip_holidays or args.skip_if_sealed or args.only_pre_open) and not args.sample:
            from idx_odt_radar.market.calendar import (
                is_pre_open_window,
                is_trading_day,
                load_holidays,
                now_wib,
                resolve_target_trade_date,
            )

            now = now_wib()
            holidays = load_holidays(settings.resolved_data_dir)
            if args.skip_holidays and not is_trading_day(now.date(), holidays):
                print(f"Skipping morning scan: {now.date().isoformat()} is an IDX holiday/weekend.")
                return 0
            if args.only_pre_open and not is_pre_open_window(now, holidays):
                print(
                    f"Skipping morning scan: {now.isoformat()} is outside the 05:00-08:45 WIB pre-open window."
                )
                return 0
            if args.skip_if_sealed:
                target_date = resolve_target_trade_date(now, holidays)
                store = LedgerStore(settings.resolved_db_path)
                if store.has_live_valid_run(target_date):
                    print(
                        f"Skipping morning scan: {target_date.isoformat()} already has a LIVE_VALID sealed run."
                    )
                    return 0
        res = run_morning_brief(
            settings,
            sample=args.sample,
            disable_ai=args.no_ai,
            force_refresh=args.refresh,
        )
        if args.json:
            print(json.dumps(res, indent=2, ensure_ascii=False))
        else:
            print(
                f"[{res['evidence_tier']}] Trade Date: {res['trade_date']} | "
                f"Regime: {res['macro_regime']} | Active: {res['active_engine']} | "
                f"Cash Mode: {res['cash_mode']} | Seal: {res['payload_sha256'][:12]}"
            )
            print(f"Summary: {res['market_summary']}")
            for p in res["active_picks"]:
                rat = p["rationale"]
                print(
                    f"  #{p['rank']} [{p['tier']}] {p['symbol']:4s} ({p['setup_type']}) | "
                    f"Entry {p['entry_low']:.0f}-{p['entry_high']:.0f} | "
                    f"SL {p['stop_loss']:.0f} | TP1 {p['tp1']:.0f} | "
                    f"Lots {p['lots']} | R:R {rat['net_rr_tp1']}x | Score {p['score']}"
                )
        return 0

    if args.command == "grade":
        target = date.fromisoformat(args.date) if args.date else None
        if args.skip_holidays and not args.sample and target is None:
            from idx_odt_radar.market.calendar import (
                is_trading_day,
                load_holidays,
                max_closed_trade_date,
                now_wib,
            )

            now = now_wib()
            today = now.date()
            if not is_trading_day(today, load_holidays(settings.resolved_data_dir)):
                store = LedgerStore(settings.resolved_db_path)
                pending = store.get_ungraded_runs_for_date(max_trade_date=max_closed_trade_date(now))
                if not pending:
                    print(
                        f"Skipping EOD grade: {today.isoformat()} is an IDX holiday/weekend and no closed runs are pending."
                    )
                    return 0
        res = run_eod_grading(settings, trade_date=target, sample=args.sample)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    if args.command == "backtest":
        res = run_backtest_job(
            settings,
            lookback_days=args.days,
            mode=args.mode,
            sample=args.sample,
        )
        print(
            f"Backtest {res.get('start_date')} -> {res.get('end_date')} "
            f"({res.get('sessions_tested', 0)} sessions)"
        )
        for row in res.get("engines", []):
            print(
                f"  {row['engine']:20s} | Picks {row['total_picks']:3d} | "
                f"Fill {row['fill_rate_pct']:5.1f}% | Win {row['win_rate_pct']:5.1f}% | "
                f"AvgNet {row['avg_net_return_pct']:+6.2f}% | PF {row['profit_factor']:4.2f} | "
                f"PnL Rp {row['cumulative_pnl_idr']:+10,.0f} | MaxDD {row['max_drawdown_pct']:4.1f}%"
            )
        return 0

    if args.command == "arena":
        tiers = ["LIVE_VALID"]
        if args.include_late:
            tiers.append("LATE_AFTER_OPEN")
        if args.include_sample:
            tiers.append("SAMPLE")
        store = LedgerStore(settings.resolved_db_path)
        board = store.compute_arena_scoreboard(
            evidence_tiers=tuple(tiers),
            starting_capital_idr=settings.capital_idr,
        )
        if not board["leaderboard"]:
            print(f"No graded runs found for tiers={tiers}.")
            return 0
        print(f"Arena Scoreboard (tiers={tiers}, base capital=Rp {settings.capital_idr:,}):")
        for row in board["leaderboard"]:
            print(
                f"  {row['engine']:28s} | Filled {row['filled_picks']:3d}/{row['total_picks']:<3d} | "
                f"Win {row['win_rate_pct']:5.1f}% | AvgNet {row['avg_net_return_pct']:+6.2f}% | "
                f"PF {row['profit_factor']:4.2f} | PnL Rp {row['cumulative_pnl_idr']:+10,.0f}"
            )
        return 0

    if args.command == "serve":
        from idx_odt_radar.web.app import create_app

        host = args.host or settings.host
        port = args.port or settings.port
        if args.no_scheduler:
            settings = settings.model_copy(update={"enable_scheduler": False})
        app = create_app(settings)
        uvicorn.run(app, host=host, port=port, log_level="info")
        return 0

    if args.command == "export-static":
        from pathlib import Path
        from idx_odt_radar.static_export import export_static_site

        res = export_static_site(settings, Path(args.output))
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
