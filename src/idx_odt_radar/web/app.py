"""FastAPI backend serving the IDX ODT Radar dashboard, arena scoreboard, and pipeline controls."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from idx_odt_radar.config import Settings, WEB_STATIC_DIR, load_settings
from idx_odt_radar.ledger.store import LedgerStore
from idx_odt_radar.market.calendar import now_wib
from idx_odt_radar.pipeline import run_backtest_job
from idx_odt_radar.scheduler import OdtScheduler


class LogFillRequest(BaseModel):
    pick_id: Optional[int] = None
    trade_date: str = Field(min_length=10, max_length=10)
    symbol: str = Field(min_length=2, max_length=6)
    actual_entry: float = Field(gt=0)
    actual_exit: float = Field(gt=0)
    actual_lots: int = Field(ge=1)
    notes: str = ""


class MorningTriggerRequest(BaseModel):
    sample: bool = False
    disable_ai: bool = False


class GradeTriggerRequest(BaseModel):
    sample: bool = False


class BacktestTriggerRequest(BaseModel):
    sample: bool = True
    days: int = Field(default=30, ge=5, le=120)
    mode: str = Field(default="intraday_5m")


def create_app(settings: Settings | None = None) -> FastAPI:
    cfg = settings or load_settings()
    store = LedgerStore(cfg.resolved_db_path)
    scheduler = OdtScheduler(cfg)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if cfg.enable_scheduler:
            scheduler.start()
        try:
            yield
        finally:
            scheduler.stop()

    app = FastAPI(title="IDX ODT Radar", version="0.1.0", lifespan=lifespan)
    app.state.settings = cfg
    app.state.store = store
    app.state.scheduler = scheduler

    if WEB_STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(WEB_STATIC_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(WEB_STATIC_DIR / "index.html")

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        runs = store.list_runs(limit=5)
        return {
            "status": "ok",
            "now_wib": now_wib().isoformat(),
            "capital_idr": cfg.capital_idr,
            "price_range_idr": [cfg.min_price_idr, cfg.max_price_idr],
            "min_turnover_idr": cfg.min_turnover_idr,
            "round_trip_fee_pct": round(cfg.round_trip_fee_pct * 100.0, 2),
            "slippage_ticks": cfg.slippage_ticks,
            "gemini_configured": bool((cfg.gemini_api_key or "").strip()),
            "gemini_model": cfg.gemini_model,
            "scheduler": scheduler.status_snapshot(),
            "recent_run_count": len(runs),
        }

    @app.get("/api/runs")
    def list_runs(limit: int = Query(default=30, ge=1, le=200)) -> dict[str, Any]:
        return {"runs": store.list_runs(limit=limit)}

    @app.get("/api/brief/latest")
    def latest_brief(run_id: Optional[int] = Query(default=None)) -> dict[str, Any]:
        run = store.get_run_detail(run_id) if run_id is not None else store.get_latest_run()
        return {"run": run}

    @app.get("/api/arena")
    def arena_scoreboard(
        include_late: bool = Query(default=False),
        include_sample: bool = Query(default=False),
    ) -> dict[str, Any]:
        tiers = ["LIVE_VALID"]
        if include_late:
            tiers.append("LATE_AFTER_OPEN")
        if include_sample:
            tiers.append("SAMPLE")
        return store.compute_arena_scoreboard(
            evidence_tiers=tuple(tiers),
            starting_capital_idr=cfg.capital_idr,
        )

    @app.get("/api/fills")
    def list_fills() -> dict[str, Any]:
        fills = store.list_real_fills(limit=100)
        total_pnl = round(sum(f["actual_net_pnl_idr"] for f in fills), 2)
        wins = sum(1 for f in fills if f["actual_net_pnl_idr"] > 0)
        win_rate = round((wins / len(fills)) * 100.0, 1) if fills else 0.0
        paired = [f for f in fills if f["paper_net_return_pct"] is not None]
        avg_gap = (
            round(
                sum(f["actual_net_return_pct"] - f["paper_net_return_pct"] for f in paired)
                / len(paired),
                2,
            )
            if paired
            else None
        )
        return {
            "fills": fills,
            "summary": {
                "count": len(fills),
                "wins": wins,
                "win_rate_pct": win_rate,
                "cumulative_pnl_idr": total_pnl,
                "avg_real_vs_paper_gap_pct": avg_gap,
            },
        }

    @app.post("/api/fills")
    def create_fill(payload: LogFillRequest) -> dict[str, Any]:
        created = store.log_real_fill(
            pick_id=payload.pick_id,
            trade_date=payload.trade_date,
            symbol=payload.symbol,
            actual_entry=payload.actual_entry,
            actual_exit=payload.actual_exit,
            actual_lots=payload.actual_lots,
            buy_fee_pct=cfg.buy_fee_pct,
            sell_fee_pct=cfg.sell_fee_pct,
            notes=payload.notes,
        )
        return {"fill": created}

    @app.get("/api/backtest/latest")
    def latest_backtest() -> dict[str, Any]:
        return {"backtest": store.get_latest_backtest()}

    @app.post("/api/actions/morning")
    def trigger_morning(payload: MorningTriggerRequest) -> dict[str, Any]:
        try:
            res = scheduler.trigger_morning_now(
                sample=payload.sample,
                disable_ai=payload.disable_ai,
            )
            return {"ok": True, "result": res}
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.post("/api/actions/grade")
    def trigger_grade(payload: GradeTriggerRequest) -> dict[str, Any]:
        try:
            res = scheduler.trigger_eod_now(sample=payload.sample)
            return {"ok": True, "result": res}
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.post("/api/actions/backtest")
    def trigger_backtest(payload: BacktestTriggerRequest) -> dict[str, Any]:
        if payload.mode not in ("intraday_5m", "daily"):
            raise HTTPException(status_code=400, detail="mode must be intraday_5m or daily")
        try:
            res = run_backtest_job(
                cfg,
                lookback_days=payload.days,
                mode=payload.mode,
                sample=payload.sample,
            )
            return {"ok": True, "result": res}
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    return app
