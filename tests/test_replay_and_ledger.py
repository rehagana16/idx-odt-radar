from datetime import date, datetime, time

from idx_odt_radar.config import Settings
from idx_odt_radar.grading.replay import grade_pick_with_5m_bars
from idx_odt_radar.ledger.store import LedgerStore
from idx_odt_radar.market.calendar import WIB
from idx_odt_radar.models import IntradayBar
from idx_odt_radar.pipeline import run_morning_brief


def _bar(t: time, o: float, h: float, lo: float, c: float, v: int = 10000) -> IntradayBar:
    return IntradayBar("TEST", datetime.combine(date(2026, 12, 2), t, tzinfo=WIB), o, h, lo, c, v)


def _sample_pick() -> dict:
    return {
        "pick_id": 1,
        "symbol": "TEST",
        "engine_name": "ensemble_v1",
        "entry_low": 990.0,
        "entry_high": 1010.0,
        "stop_loss": 970.0,
        "tp1": 1060.0,
        "tp2": 1100.0,
        "lots": 4,
        "rationale": {"reference_close": 1000.0},
    }


def test_5m_replay_missed_gap_up_is_never_a_win(tmp_path):
    settings = Settings(project_root=tmp_path)
    bars = [
        _bar(time(9, 0), 1040, 1080, 1030, 1075),
        _bar(time(9, 5), 1075, 1100, 1070, 1095),
    ]
    out = grade_pick_with_5m_bars(_sample_pick(), bars, date(2026, 12, 2), settings)
    assert out.status == "MISSED_GAP_UP"
    assert out.net_pnl_idr == 0.0
    assert out.fill_price is None


def test_5m_replay_same_bar_sl_tp_conflict_uses_conservative_sl_first(tmp_path):
    settings = Settings(project_root=tmp_path, slippage_ticks=1)
    bars = [
        _bar(time(9, 5), 1000, 1005, 995, 1000),  # fills at 1000 + 1 tick (5) = 1005
        _bar(time(9, 10), 1000, 1080, 960, 1070),  # touches BOTH TP1 (1060) and SL (970) in same bar!
    ]
    out = grade_pick_with_5m_bars(_sample_pick(), bars, date(2026, 12, 2), settings)
    assert out.status == "LOSS_SL"
    assert out.same_bar_conflict is True
    assert out.fill_price == 1005.0
    assert out.exit_price == 965.0  # 970 - 1 tick (5)
    assert out.net_pnl_idr < 0


def test_5m_replay_clean_tp1_win_deducts_fees_and_slippage(tmp_path):
    settings = Settings(project_root=tmp_path, slippage_ticks=1, buy_fee_pct=0.0015, sell_fee_pct=0.0025)
    bars = [
        _bar(time(9, 5), 1000, 1010, 995, 1005),  # fills at 1005
        _bar(time(9, 30), 1005, 1065, 1005, 1060),  # hits TP1=1060 -> exit 1055
    ]
    out = grade_pick_with_5m_bars(_sample_pick(), bars, date(2026, 12, 2), settings)
    assert out.status == "WIN_TP1"
    assert out.fill_price == 1005.0
    assert out.exit_price == 1055.0
    # 4 lots = 400 shares; buy=402,000; sell=422,000; fees=603 + 1055 = 1658 -> net=18,342
    assert out.net_pnl_idr == 18342.0


def test_5m_replay_time_stop_at_1550_wib(tmp_path):
    settings = Settings(project_root=tmp_path, slippage_ticks=1)
    bars = [
        _bar(time(9, 0), 1000, 1010, 995, 1005),
        _bar(time(15, 45), 1020, 1030, 1015, 1025),
        _bar(time(15, 55), 1025, 1120, 1025, 1110),  # after 15:50 force exit, must be ignored!
    ]
    out = grade_pick_with_5m_bars(_sample_pick(), bars, date(2026, 12, 2), settings)
    assert out.status == "WIN_TIME"
    assert out.exit_time_wib == "15:45"
    assert out.exit_price == 1020.0  # 1025 - 1 tick


def test_ledger_immutability_preserves_first_live_valid_seal(tmp_path):
    settings = Settings(project_root=tmp_path, db_path=tmp_path / "ledger.db")
    first = run_morning_brief(settings, sample=True, disable_ai=True)
    assert first["evidence_tier"] == "SAMPLE"
    assert len(first["payload_sha256"]) == 64

    store = LedgerStore(settings.resolved_db_path)

    # Verify duplicate LIVE_VALID seal for the same trade_date is rejected and first seal preserved
    from idx_odt_radar.engines.arena import run_arena
    from idx_odt_radar.features.engineering import compute_stock_features
    from idx_odt_radar.sample_loader import generate_sample_bundle

    bundle = generate_sample_bundle()
    td = bundle["trade_date"]
    feats = [
        f
        for s in bundle["universe"]
        if not s.is_fca and s.symbol not in ("BBCA", "FCAP")
        for f in [compute_stock_features(s, [b for b in bundle["daily_bars"][s.symbol] if b.date < td], macro=bundle["macro"], trade_date=td)]
        if f is not None
    ]
    arena = run_arena(
        feats,
        [s for s in bundle["universe"] if not s.is_fca and s.symbol not in ("BBCA", "FCAP")],
        {k: [b for b in v if b.date < td] for k, v in bundle["daily_bars"].items()},
        [b for b in bundle["ihsg_bars"] if b.date < td],
        bundle["macro"],
        [],
        td,
        settings,
        disable_ai=True,
    )
    rid1, tier1, sha1, created1 = store.seal_morning_run(
        arena, capital_idr=1_500_000, sealed_at_wib=datetime.combine(td, time(8, 0), tzinfo=WIB), is_sample=False
    )
    rid2, tier2, sha2, created2 = store.seal_morning_run(
        arena, capital_idr=1_500_000, sealed_at_wib=datetime.combine(td, time(8, 20), tzinfo=WIB), is_sample=False
    )
    assert tier1 == "LIVE_VALID" and created1 is True
    assert tier2 == "LIVE_VALID" and created2 is False
    assert rid1 == rid2 and sha1 == sha2
    assert store.has_live_valid_run(td) is True
    assert store.has_live_valid_run(date(2099, 1, 1)) is False

    fill = store.log_real_fill(
        pick_id=first["active_picks"][0]["pick_id"],
        trade_date=first["trade_date"],
        symbol=first["active_picks"][0]["symbol"],
        actual_entry=1000.0,
        actual_exit=1050.0,
        actual_lots=2,
        notes="Test broker execution",
    )
    assert fill["actual_net_pnl_idr"] > 0
    assert len(store.list_real_fills()) == 1


def test_cli_morning_skip_if_sealed_prevents_late_duplicate(tmp_path, monkeypatch):
    from idx_odt_radar import cli
    from idx_odt_radar.engines.arena import run_arena
    from idx_odt_radar.features.engineering import compute_stock_features
    from idx_odt_radar.sample_loader import generate_sample_bundle

    settings = Settings(project_root=tmp_path, db_path=tmp_path / "ledger.db")
    store = LedgerStore(settings.resolved_db_path)

    bundle = generate_sample_bundle()
    td = bundle["trade_date"]
    feats = [
        f
        for s in bundle["universe"]
        if not s.is_fca and s.symbol not in ("BBCA", "FCAP")
        for f in [
            compute_stock_features(
                s,
                [b for b in bundle["daily_bars"][s.symbol] if b.date < td],
                macro=bundle["macro"],
                trade_date=td,
            )
        ]
        if f is not None
    ]
    arena = run_arena(
        feats,
        [s for s in bundle["universe"] if not s.is_fca and s.symbol not in ("BBCA", "FCAP")],
        {k: [b for b in v if b.date < td] for k, v in bundle["daily_bars"].items()},
        [b for b in bundle["ihsg_bars"] if b.date < td],
        bundle["macro"],
        [],
        td,
        settings,
        disable_ai=True,
    )
    store.seal_morning_run(
        arena,
        capital_idr=1_500_000,
        sealed_at_wib=datetime.combine(td, time(8, 0), tzinfo=WIB),
        is_sample=False,
    )

    called = False

    def _fail_if_called(*args, **kwargs):
        nonlocal called
        called = True
        raise AssertionError("run_morning_brief should be skipped when already sealed LIVE_VALID")

    monkeypatch.setattr(cli, "load_settings", lambda: settings)
    monkeypatch.setattr(cli, "run_morning_brief", _fail_if_called)
    monkeypatch.setattr(
        "idx_odt_radar.market.calendar.now_wib",
        lambda: datetime.combine(td, time(9, 15), tzinfo=WIB),
    )

    rc = cli.main(["morning", "--skip-holidays", "--skip-if-sealed"])
    assert rc == 0
    assert called is False


def test_cli_morning_only_pre_open_blocks_delayed_evening_and_early_runs(tmp_path, monkeypatch):
    from idx_odt_radar import cli

    settings = Settings(project_root=tmp_path, db_path=tmp_path / "ledger.db")
    called = False

    def _fail_if_called(*args, **kwargs):
        nonlocal called
        called = True
        raise AssertionError("Delayed morning cron outside 05:00-08:45 WIB must not run")

    monkeypatch.setattr(cli, "load_settings", lambda: settings)
    monkeypatch.setattr(cli, "run_morning_brief", _fail_if_called)

    # Fri 20:27 WIB (delayed morning cron that previously rolled over and poisoned Mon 2026-12-07)
    monkeypatch.setattr(
        "idx_odt_radar.market.calendar.now_wib",
        lambda: datetime(2026, 12, 4, 20, 27, tzinfo=WIB),
    )
    assert cli.main(["morning", "--skip-holidays", "--skip-if-sealed", "--only-pre-open"]) == 0
    assert called is False

    # Fri 01:17 WIB (overnight delay before US close)
    monkeypatch.setattr(
        "idx_odt_radar.market.calendar.now_wib",
        lambda: datetime(2026, 12, 4, 1, 17, tzinfo=WIB),
    )
    assert cli.main(["morning", "--skip-holidays", "--skip-if-sealed", "--only-pre-open"]) == 0
    assert called is False


def test_cli_grade_skip_holidays_still_grades_pending_closed_session(tmp_path, monkeypatch):
    from idx_odt_radar import cli
    from idx_odt_radar.engines.arena import run_arena
    from idx_odt_radar.features.engineering import compute_stock_features
    from idx_odt_radar.sample_loader import generate_sample_bundle

    settings = Settings(project_root=tmp_path, db_path=tmp_path / "ledger.db")
    store = LedgerStore(settings.resolved_db_path)

    # Seed an ungraded Friday 2026-12-04 run and a future Monday 2026-12-07 run
    bundle = generate_sample_bundle()
    td_sample = bundle["trade_date"]
    feats = [
        f
        for s in bundle["universe"]
        if not s.is_fca and s.symbol not in ("BBCA", "FCAP")
        for f in [
            compute_stock_features(
                s,
                [b for b in bundle["daily_bars"][s.symbol] if b.date < td_sample],
                macro=bundle["macro"],
                trade_date=td_sample,
            )
        ]
        if f is not None
    ]
    fri = date(2026, 12, 4)
    mon = date(2026, 12, 7)
    arena_fri = run_arena(
        feats,
        [s for s in bundle["universe"] if not s.is_fca and s.symbol not in ("BBCA", "FCAP")],
        {k: [b for b in v if b.date < td_sample] for k, v in bundle["daily_bars"].items()},
        [b for b in bundle["ihsg_bars"] if b.date < td_sample],
        bundle["macro"],
        [],
        fri,
        settings,
        disable_ai=True,
    )
    store.seal_morning_run(
        arena_fri,
        capital_idr=1_500_000,
        sealed_at_wib=datetime(2026, 12, 4, 8, 15, tzinfo=WIB),
        is_sample=False,
    )
    arena_mon = run_arena(
        feats,
        [s for s in bundle["universe"] if not s.is_fca and s.symbol not in ("BBCA", "FCAP")],
        {k: [b for b in v if b.date < td_sample] for k, v in bundle["daily_bars"].items()},
        [b for b in bundle["ihsg_bars"] if b.date < td_sample],
        bundle["macro"],
        [],
        mon,
        settings,
        disable_ai=True,
    )
    store.seal_morning_run(
        arena_mon,
        capital_idr=1_500_000,
        sealed_at_wib=datetime(2026, 12, 4, 20, 28, tzinfo=WIB),
        is_sample=False,
    )

    # Saturday 01:20 WIB: max_closed_trade_date is 2026-12-04 -> only Fri is eligible, not Mon
    pending = store.get_ungraded_runs_for_date(max_trade_date=date(2026, 12, 4))
    assert [r["trade_date"] for r in pending] == ["2026-12-04"]

    grade_calls = []

    def _fake_grade(cfg, *, trade_date=None, sample=False):
        grade_calls.append((trade_date, sample))
        return {"runs_graded": 1, "picks_graded": 1, "trade_dates": ["2026-12-04"]}

    monkeypatch.setattr(cli, "load_settings", lambda: settings)
    monkeypatch.setattr(cli, "run_eod_grading", _fake_grade)
    monkeypatch.setattr(
        "idx_odt_radar.market.calendar.now_wib",
        lambda: datetime(2026, 12, 5, 1, 20, tzinfo=WIB),
    )

    assert cli.main(["grade", "--skip-holidays"]) == 0
    assert len(grade_calls) == 1

    # When no closed runs remain pending on a holiday/weekend, grade --skip-holidays skips cleanly
    empty_settings = Settings(project_root=tmp_path / "empty", db_path=tmp_path / "empty" / "ledger.db")
    monkeypatch.setattr(cli, "load_settings", lambda: empty_settings)
    assert cli.main(["grade", "--skip-holidays"]) == 0
    assert len(grade_calls) == 1
