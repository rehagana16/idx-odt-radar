from fastapi.testclient import TestClient

from idx_odt_radar.config import Settings
from idx_odt_radar.pipeline import run_backtest_job, run_eod_grading, run_morning_brief
from idx_odt_radar.web.app import create_app


def test_full_offline_pipeline_and_web_api(tmp_path):
    settings = Settings(
        project_root=tmp_path,
        db_path=tmp_path / "data" / "odt_ledger.db",
        cache_dir=tmp_path / ".cache",
        enable_scheduler=False,
        gemini_api_key=None,
    )

    brief = run_morning_brief(settings, sample=True, disable_ai=True)
    assert brief["evidence_tier"] == "SAMPLE"
    assert brief["data_health"]["excluded"]["fca_board"] == 1
    assert brief["data_health"]["excluded"]["fca_intraday"] == 1
    assert "FCAP" in brief["data_health"]["fca_intraday_caught"]
    assert brief["data_health"]["excluded"]["price_cap"] == 1  # BBCA > Rp 5,000 excluded
    assert len(brief["active_picks"]) >= 1

    grade_res = run_eod_grading(settings, sample=True)
    assert grade_res["runs_graded"] == 1
    assert grade_res["picks_graded"] >= 1

    bt_res = run_backtest_job(settings, lookback_days=20, mode="intraday_5m", sample=True)
    assert bt_res["sessions_tested"] == 20
    assert len(bt_res["engines"]) >= 1

    app = create_app(settings)
    with TestClient(app) as client:
        r_html = client.get("/")
        assert r_html.status_code == 200
        assert "IDX ODT RADAR" in r_html.text

        r_health = client.get("/api/health")
        assert r_health.status_code == 200
        assert r_health.json()["status"] == "ok"

        r_brief = client.get("/api/brief/latest")
        assert r_brief.status_code == 200
        assert r_brief.json()["run"]["run_id"] == brief["run_id"]

        r_arena = client.get("/api/arena?include_sample=true")
        assert r_arena.status_code == 200
        assert len(r_arena.json()["leaderboard"]) >= 1

        first_pick = brief["active_picks"][0]
        r_post_fill = client.post(
            "/api/fills",
            json={
                "pick_id": first_pick["pick_id"],
                "trade_date": brief["trade_date"],
                "symbol": first_pick["symbol"],
                "actual_entry": first_pick["entry_high"],
                "actual_exit": first_pick["tp1"],
                "actual_lots": first_pick["lots"],
                "notes": "E2E API fill test",
            },
        )
        assert r_post_fill.status_code == 200
        assert r_post_fill.json()["fill"]["actual_net_pnl_idr"] > 0

        r_fills = client.get("/api/fills")
        assert r_fills.status_code == 200
        assert r_fills.json()["summary"]["count"] == 1

        r_bt = client.get("/api/backtest/latest")
        assert r_bt.status_code == 200
        assert r_bt.json()["backtest"]["summary"]["sessions_tested"] == 20
