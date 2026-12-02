import json

from idx_odt_radar.config import Settings
from idx_odt_radar.pipeline import run_backtest_job, run_eod_grading, run_morning_brief
from idx_odt_radar.static_export import export_static_site


def test_static_export_generates_complete_github_pages_bundle(tmp_path):
    settings = Settings(
        project_root=tmp_path,
        db_path=tmp_path / "data" / "odt_ledger.db",
        cache_dir=tmp_path / ".cache",
        enable_scheduler=False,
        gemini_api_key=None,
    )

    brief = run_morning_brief(settings, sample=True, disable_ai=True)
    run_eod_grading(settings, sample=True)
    run_backtest_job(settings, lookback_days=15, mode="intraday_5m", sample=True)

    site_dir = tmp_path / "site"
    res = export_static_site(settings, site_dir)
    assert res["runs_exported"] == 1
    assert res["latest_run_id"] == brief["run_id"]

    index_html = (site_dir / "index.html").read_text(encoding="utf-8")
    assert "window.__ODT_STATIC__ = true;" in index_html
    assert 'href="./styles.css"' in index_html
    assert 'src="./app.js"' in index_html
    assert "/static/" not in index_html
    assert (site_dir / ".nojekyll").exists()

    health = json.loads((site_dir / "api" / "health.json").read_text(encoding="utf-8"))
    assert health["mode"] == "STATIC_GITHUB_PAGES"
    assert health["recent_run_count"] == 1

    runs = json.loads((site_dir / "api" / "runs.json").read_text(encoding="utf-8"))
    assert len(runs["runs"]) == 1

    run_file = site_dir / "api" / "runs" / f"{brief['run_id']}.json"
    assert run_file.exists()
    run_detail = json.loads(run_file.read_text(encoding="utf-8"))
    assert run_detail["run"]["run_id"] == brief["run_id"]

    arena_all = json.loads((site_dir / "api" / "arena_all.json").read_text(encoding="utf-8"))
    assert len(arena_all["leaderboard"]) >= 1

    bt = json.loads((site_dir / "api" / "backtest_latest.json").read_text(encoding="utf-8"))
    assert bt["backtest"]["summary"]["sessions_tested"] == 15
