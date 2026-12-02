"""Static site exporter for zero-cost GitHub Pages deployment."""

from __future__ import annotations

import json
import shutil
import sqlite3
from pathlib import Path
from typing import Any

from idx_odt_radar.config import Settings, WEB_STATIC_DIR
from idx_odt_radar.ledger.store import LedgerStore
from idx_odt_radar.market.calendar import now_wib


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def checkpoint_sqlite(db_path: Path) -> None:
    """Flush WAL frames into the main SQLite file so committing a single .db file is safe."""
    if not db_path.exists():
        return
    conn = sqlite3.connect(db_path)
    try:
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
    finally:
        conn.close()


def export_static_site(settings: Settings, output_dir: Path) -> dict[str, Any]:
    """Export the full dashboard and pre-rendered API JSON payloads to ``output_dir``."""
    out = Path(output_dir).resolve()
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    api_dir = out / "api"
    runs_dir = api_dir / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    # Copy CSS/JS and rewrite index.html for relative GitHub Pages subpaths
    shutil.copy2(WEB_STATIC_DIR / "styles.css", out / "styles.css")
    shutil.copy2(WEB_STATIC_DIR / "app.js", out / "app.js")

    raw_html = (WEB_STATIC_DIR / "index.html").read_text(encoding="utf-8")
    static_html = (
        raw_html.replace('href="/static/styles.css"', 'href="./styles.css"')
        .replace(
            '<script src="/static/app.js"></script>',
            '<script>window.__ODT_STATIC__ = true;</script>\n  <script src="./app.js"></script>',
        )
    )
    (out / "index.html").write_text(static_html, encoding="utf-8")
    (out / ".nojekyll").write_text("", encoding="utf-8")

    store = LedgerStore(settings.resolved_db_path)
    runs = store.list_runs(limit=30)
    latest_run = store.get_latest_run()

    health_payload = {
        "status": "ok",
        "mode": "STATIC_GITHUB_PAGES",
        "now_wib": now_wib().isoformat(),
        "exported_at_wib": now_wib().isoformat(),
        "capital_idr": settings.capital_idr,
        "price_range_idr": [settings.min_price_idr, settings.max_price_idr],
        "min_turnover_idr": settings.min_turnover_idr,
        "round_trip_fee_pct": round(settings.round_trip_fee_pct * 100.0, 2),
        "slippage_ticks": settings.slippage_ticks,
        "gemini_configured": bool((settings.gemini_api_key or "").strip()),
        "gemini_model": settings.gemini_model,
        "scheduler": {
            "running": True,
            "busy": False,
            "jobs": [
                {"id": "gh_actions_morning_0740_wib", "next_run_wib": "Mon-Fri 07:40 WIB (GitHub Actions)"},
                {"id": "gh_actions_eod_1635_wib", "next_run_wib": "Mon-Fri 16:35 WIB (GitHub Actions)"},
            ],
        },
        "recent_run_count": len(runs),
    }

    _write_json(api_dir / "health.json", health_payload)
    _write_json(api_dir / "runs.json", {"runs": runs})
    _write_json(api_dir / "brief_latest.json", {"run": latest_run})

    for run_summary in runs:
        rid = int(run_summary["run_id"])
        detail = store.get_run_detail(rid)
        _write_json(runs_dir / f"{rid}.json", {"run": detail})

    # Export all 4 arena filter combinations used by the UI checkboxes
    arena_combos = {
        "arena_live.json": ("LIVE_VALID",),
        "arena_live_late.json": ("LIVE_VALID", "LATE_AFTER_OPEN"),
        "arena_live_sample.json": ("LIVE_VALID", "SAMPLE"),
        "arena_all.json": ("LIVE_VALID", "LATE_AFTER_OPEN", "SAMPLE"),
    }
    for filename, tiers in arena_combos.items():
        board = store.compute_arena_scoreboard(
            evidence_tiers=tiers,
            starting_capital_idr=settings.capital_idr,
        )
        _write_json(api_dir / filename, board)

    _write_json(api_dir / "backtest_latest.json", {"backtest": store.get_latest_backtest()})
    _write_json(
        api_dir / "fills.json",
        {
            "fills": store.list_real_fills(limit=100),
            "summary": {
                "count": 0,
                "wins": 0,
                "win_rate_pct": 0.0,
                "cumulative_pnl_idr": 0.0,
                "avg_real_vs_paper_gap_pct": None,
            },
        },
    )

    checkpoint_sqlite(settings.resolved_db_path)

    return {
        "output_dir": str(out),
        "runs_exported": len(runs),
        "latest_run_id": latest_run["run_id"] if latest_run else None,
        "exported_at_wib": health_payload["exported_at_wib"],
    }
