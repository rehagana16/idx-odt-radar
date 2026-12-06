"""SQLite append-only ledger with pre-08:45 WIB SHA-256 sealing, arena aggregation, and real-fill journal."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections import defaultdict
from datetime import date, datetime
from pathlib import Path
from typing import Any, Optional

from idx_odt_radar.engines.arena import ArenaOutput
from idx_odt_radar.market.calendar import classify_evidence_tier, ensure_wib, now_wib
from idx_odt_radar.market.idx_rules import LOT_SIZE
from idx_odt_radar.models import GradeOutcome

SCHEMA_SQL = """
PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS runs (
    run_id INTEGER PRIMARY KEY AUTOINCREMENT,
    trade_date TEXT NOT NULL,
    created_at_wib TEXT NOT NULL,
    evidence_tier TEXT NOT NULL,
    macro_regime TEXT NOT NULL,
    cash_mode INTEGER NOT NULL,
    active_engine TEXT NOT NULL,
    gemini_status TEXT NOT NULL,
    market_summary TEXT NOT NULL,
    capital_idr INTEGER NOT NULL,
    macro_json TEXT NOT NULL,
    ml_summary_json TEXT NOT NULL,
    vetoed_json TEXT NOT NULL,
    data_health_json TEXT NOT NULL,
    payload_sha256 TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_runs_date_tier ON runs(trade_date, evidence_tier);

CREATE TABLE IF NOT EXISTS picks (
    pick_id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id INTEGER NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    engine_name TEXT NOT NULL,
    rank INTEGER NOT NULL,
    tier TEXT NOT NULL,
    symbol TEXT NOT NULL,
    setup_type TEXT NOT NULL,
    entry_low REAL NOT NULL,
    entry_high REAL NOT NULL,
    stop_loss REAL NOT NULL,
    tp1 REAL NOT NULL,
    tp2 REAL NOT NULL,
    lots INTEGER NOT NULL,
    score REAL NOT NULL,
    win_prob REAL,
    rationale_json TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_picks_run_engine ON picks(run_id, engine_name);

CREATE TABLE IF NOT EXISTS grades (
    grade_id INTEGER PRIMARY KEY AUTOINCREMENT,
    pick_id INTEGER NOT NULL UNIQUE REFERENCES picks(pick_id) ON DELETE CASCADE,
    graded_at_wib TEXT NOT NULL,
    data_source TEXT NOT NULL,
    status TEXT NOT NULL,
    fill_price REAL,
    fill_time_wib TEXT,
    exit_price REAL,
    exit_time_wib TEXT,
    gross_return_pct REAL NOT NULL,
    net_return_pct REAL NOT NULL,
    net_pnl_idr REAL NOT NULL,
    same_bar_conflict INTEGER NOT NULL DEFAULT 0,
    arb_lock_warning INTEGER NOT NULL DEFAULT 0,
    tp2_reached INTEGER NOT NULL DEFAULT 0,
    ihsg_intraday_return_pct REAL,
    intraday_path_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS real_fills (
    fill_id INTEGER PRIMARY KEY AUTOINCREMENT,
    pick_id INTEGER REFERENCES picks(pick_id) ON DELETE SET NULL,
    trade_date TEXT NOT NULL,
    symbol TEXT NOT NULL,
    actual_entry REAL NOT NULL,
    actual_exit REAL NOT NULL,
    actual_lots INTEGER NOT NULL,
    actual_fee_idr REAL NOT NULL,
    actual_net_pnl_idr REAL NOT NULL,
    actual_net_return_pct REAL NOT NULL,
    notes TEXT NOT NULL DEFAULT '',
    logged_at_wib TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS backtest_runs (
    backtest_id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at_wib TEXT NOT NULL,
    mode TEXT NOT NULL,
    start_date TEXT NOT NULL,
    end_date TEXT NOT NULL,
    summary_json TEXT NOT NULL
);
"""


def _canonical_sha256(payload: dict[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class LedgerStore:
    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(SCHEMA_SQL)

    def seal_morning_run(
        self,
        arena: ArenaOutput,
        *,
        capital_idr: int,
        sealed_at_wib: datetime | None = None,
        is_sample: bool = False,
        data_health: dict[str, Any] | None = None,
    ) -> tuple[int, str, str, bool]:
        """Seal morning brief into immutable SQLite ledger.

        Returns ``(run_id, evidence_tier, payload_sha256, created_new)``.
        If a ``LIVE_VALID`` run already exists for ``arena.trade_date``, returns the existing
        immutable run without overwriting it.
        """
        ts = ensure_wib(sealed_at_wib or now_wib())
        evidence_tier = classify_evidence_tier(arena.trade_date, ts, is_sample=is_sample)
        trade_date_str = arena.trade_date.isoformat()

        with self._connect() as conn:
            if evidence_tier == "LIVE_VALID":
                existing = conn.execute(
                    "SELECT run_id, payload_sha256 FROM runs WHERE trade_date = ? AND evidence_tier = 'LIVE_VALID' LIMIT 1",
                    (trade_date_str,),
                ).fetchone()
                if existing is not None:
                    return int(existing["run_id"]), "LIVE_VALID", str(existing["payload_sha256"]), False

            picks_payload = []
            for p in arena.all_picks:
                picks_payload.append(
                    {
                        "engine_name": p.engine_name,
                        "rank": p.rank,
                        "tier": p.tier,
                        "symbol": p.symbol,
                        "setup_type": p.setup_type,
                        "entry_low": p.plan.entry_low,
                        "entry_high": p.plan.entry_high,
                        "stop_loss": p.plan.stop_loss,
                        "tp1": p.plan.tp1,
                        "tp2": p.plan.tp2,
                        "lots": p.plan.lots,
                        "score": p.score,
                        "win_prob": p.win_prob,
                    }
                )

            digest = _canonical_sha256(
                {
                    "trade_date": trade_date_str,
                    "created_at_wib": ts.isoformat(),
                    "evidence_tier": evidence_tier,
                    "macro_regime": arena.macro.regime,
                    "cash_mode": arena.cash_mode,
                    "active_engine": arena.active_engine,
                    "picks": picks_payload,
                }
            )

            ml_summary_dict = {
                "backend": arena.ml_summary.backend,
                "train_samples": arena.ml_summary.train_samples,
                "val_samples": arena.ml_summary.val_samples,
                "val_auc": arena.ml_summary.val_auc,
                "val_brier": arena.ml_summary.val_brier,
                "positive_rate": arena.ml_summary.positive_rate,
                "top_features": list(arena.ml_summary.top_features),
            }

            cur = conn.execute(
                """
                INSERT INTO runs (
                    trade_date, created_at_wib, evidence_tier, macro_regime, cash_mode,
                    active_engine, gemini_status, market_summary, capital_idr,
                    macro_json, ml_summary_json, vetoed_json, data_health_json, payload_sha256
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    trade_date_str,
                    ts.isoformat(),
                    evidence_tier,
                    arena.macro.regime,
                    int(arena.cash_mode),
                    arena.active_engine,
                    arena.gemini_status,
                    arena.market_summary,
                    int(capital_idr),
                    json.dumps(arena.macro.to_dict(), ensure_ascii=False),
                    json.dumps(ml_summary_dict, ensure_ascii=False),
                    json.dumps(arena.vetoed, ensure_ascii=False),
                    json.dumps(data_health or {}, ensure_ascii=False),
                    digest,
                ),
            )
            run_id = int(cur.lastrowid)

            for p in arena.all_picks:
                conn.execute(
                    """
                    INSERT INTO picks (
                        run_id, engine_name, rank, tier, symbol, setup_type,
                        entry_low, entry_high, stop_loss, tp1, tp2, lots,
                        score, win_prob, rationale_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        run_id,
                        p.engine_name,
                        p.rank,
                        p.tier,
                        p.symbol,
                        p.setup_type,
                        p.plan.entry_low,
                        p.plan.entry_high,
                        p.plan.stop_loss,
                        p.plan.tp1,
                        p.plan.tp2,
                        p.plan.lots,
                        p.score,
                        p.win_prob,
                        json.dumps(p.to_rationale_dict(), ensure_ascii=False),
                    ),
                )

            return run_id, evidence_tier, digest, True

    def has_live_valid_run(self, trade_date: date) -> bool:
        """Return True if a LIVE_VALID sealed run already exists for ``trade_date``."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT 1 FROM runs WHERE trade_date = ? AND evidence_tier = 'LIVE_VALID' LIMIT 1",
                (trade_date.isoformat(),),
            ).fetchone()
            return row is not None

    def get_run_detail(self, run_id: int) -> Optional[dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
            if row is None:
                return None
            return self._hydrate_run(conn, row)

    def get_latest_run(self, *, trade_date: date | None = None) -> Optional[dict[str, Any]]:
        with self._connect() as conn:
            if trade_date is not None:
                row = conn.execute(
                    """
                    SELECT * FROM runs WHERE trade_date = ?
                    ORDER BY CASE evidence_tier WHEN 'LIVE_VALID' THEN 0 WHEN 'LATE_AFTER_OPEN' THEN 1 ELSE 2 END,
                             run_id DESC
                    LIMIT 1
                    """,
                    (trade_date.isoformat(),),
                ).fetchone()
            else:
                row = conn.execute(
                    "SELECT * FROM runs ORDER BY trade_date DESC, run_id DESC LIMIT 1"
                ).fetchone()
            if row is None:
                return None
            return self._hydrate_run(conn, row)

    def list_runs(self, limit: int = 30) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT r.run_id, r.trade_date, r.created_at_wib, r.evidence_tier,
                       r.macro_regime, r.cash_mode, r.active_engine, r.payload_sha256,
                       COUNT(p.pick_id) AS pick_count,
                       COUNT(g.grade_id) AS graded_count
                FROM runs r
                LEFT JOIN picks p ON p.run_id = r.run_id
                LEFT JOIN grades g ON g.pick_id = p.pick_id
                GROUP BY r.run_id
                ORDER BY r.trade_date DESC, r.run_id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]

    def _hydrate_run(self, conn: sqlite3.Connection, row: sqlite3.Row) -> dict[str, Any]:
        picks_rows = conn.execute(
            """
            SELECT p.*, g.status AS grade_status, g.data_source AS grade_data_source,
                   g.fill_price, g.fill_time_wib, g.exit_price, g.exit_time_wib,
                   g.gross_return_pct, g.net_return_pct, g.net_pnl_idr,
                   g.same_bar_conflict, g.arb_lock_warning, g.tp2_reached,
                   g.ihsg_intraday_return_pct, g.intraday_path_json
            FROM picks p
            LEFT JOIN grades g ON g.pick_id = p.pick_id
            WHERE p.run_id = ?
            ORDER BY p.engine_name, p.rank
            """,
            (row["run_id"],),
        ).fetchall()

        picks_by_engine: dict[str, list[dict[str, Any]]] = defaultdict(list)
        all_picks: list[dict[str, Any]] = []
        for pr in picks_rows:
            item = dict(pr)
            item["rationale"] = json.loads(item.pop("rationale_json"))
            path_json = item.pop("intraday_path_json")
            item["intraday_path"] = json.loads(path_json) if path_json else []
            picks_by_engine[item["engine_name"]].append(item)
            all_picks.append(item)

        return {
            "run_id": row["run_id"],
            "trade_date": row["trade_date"],
            "created_at_wib": row["created_at_wib"],
            "evidence_tier": row["evidence_tier"],
            "macro_regime": row["macro_regime"],
            "cash_mode": bool(row["cash_mode"]),
            "active_engine": row["active_engine"],
            "gemini_status": row["gemini_status"],
            "market_summary": row["market_summary"],
            "capital_idr": row["capital_idr"],
            "macro": json.loads(row["macro_json"]),
            "ml_summary": json.loads(row["ml_summary_json"]),
            "vetoed": json.loads(row["vetoed_json"]),
            "data_health": json.loads(row["data_health_json"]),
            "payload_sha256": row["payload_sha256"],
            "picks_by_engine": dict(picks_by_engine),
            "active_picks": picks_by_engine.get(row["active_engine"], []),
            "all_picks": all_picks,
        }

    def get_ungraded_runs_for_date(
        self,
        trade_date: date | None = None,
        *,
        max_trade_date: date | None = None,
    ) -> list[dict[str, Any]]:
        with self._connect() as conn:
            if trade_date is not None:
                rows = conn.execute(
                    "SELECT * FROM runs WHERE trade_date = ? ORDER BY run_id DESC",
                    (trade_date.isoformat(),),
                ).fetchall()
            elif max_trade_date is not None:
                rows = conn.execute(
                    """
                    SELECT DISTINCT r.*
                    FROM runs r
                    JOIN picks p ON p.run_id = r.run_id
                    LEFT JOIN grades g ON g.pick_id = p.pick_id
                    WHERE r.trade_date <= ?
                      AND (g.grade_id IS NULL OR g.status = 'NO_DATA')
                    ORDER BY r.trade_date DESC, r.run_id DESC
                    LIMIT 10
                    """,
                    (max_trade_date.isoformat(),),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT DISTINCT r.*
                    FROM runs r
                    JOIN picks p ON p.run_id = r.run_id
                    LEFT JOIN grades g ON g.pick_id = p.pick_id
                    WHERE g.grade_id IS NULL OR g.status = 'NO_DATA'
                    ORDER BY r.trade_date DESC, r.run_id DESC
                    LIMIT 10
                    """
                ).fetchall()
            return [self._hydrate_run(conn, r) for r in rows]

    def save_grades(self, outcomes: list[GradeOutcome], *, graded_at: datetime | None = None) -> int:
        ts = ensure_wib(graded_at or now_wib()).isoformat()
        written = 0
        with self._connect() as conn:
            for out in outcomes:
                existing = conn.execute(
                    "SELECT status, data_source FROM grades WHERE pick_id = ?",
                    (out.pick_id,),
                ).fetchone()
                # Never overwrite a valid 5M_INTRADAY grade with weaker data
                if (
                    existing is not None
                    and existing["data_source"] == "5M_INTRADAY"
                    and existing["status"] != "NO_DATA"
                    and out.data_source != "5M_INTRADAY"
                ):
                    continue

                conn.execute(
                    """
                    INSERT INTO grades (
                        pick_id, graded_at_wib, data_source, status,
                        fill_price, fill_time_wib, exit_price, exit_time_wib,
                        gross_return_pct, net_return_pct, net_pnl_idr,
                        same_bar_conflict, arb_lock_warning, tp2_reached,
                        ihsg_intraday_return_pct, intraday_path_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(pick_id) DO UPDATE SET
                        graded_at_wib=excluded.graded_at_wib,
                        data_source=excluded.data_source,
                        status=excluded.status,
                        fill_price=excluded.fill_price,
                        fill_time_wib=excluded.fill_time_wib,
                        exit_price=excluded.exit_price,
                        exit_time_wib=excluded.exit_time_wib,
                        gross_return_pct=excluded.gross_return_pct,
                        net_return_pct=excluded.net_return_pct,
                        net_pnl_idr=excluded.net_pnl_idr,
                        same_bar_conflict=excluded.same_bar_conflict,
                        arb_lock_warning=excluded.arb_lock_warning,
                        tp2_reached=excluded.tp2_reached,
                        ihsg_intraday_return_pct=excluded.ihsg_intraday_return_pct,
                        intraday_path_json=excluded.intraday_path_json
                    """,
                    (
                        out.pick_id,
                        ts,
                        out.data_source,
                        out.status,
                        out.fill_price,
                        out.fill_time_wib,
                        out.exit_price,
                        out.exit_time_wib,
                        out.gross_return_pct,
                        out.net_return_pct,
                        out.net_pnl_idr,
                        int(out.same_bar_conflict),
                        int(out.arb_lock_warning),
                        int(out.tp2_reached),
                        out.ihsg_intraday_return_pct,
                        json.dumps(list(out.intraday_path), ensure_ascii=False),
                    ),
                )
                written += 1
        return written

    def log_real_fill(
        self,
        *,
        pick_id: int | None,
        trade_date: str,
        symbol: str,
        actual_entry: float,
        actual_exit: float,
        actual_lots: int,
        buy_fee_pct: float = 0.0015,
        sell_fee_pct: float = 0.0025,
        notes: str = "",
    ) -> dict[str, Any]:
        shares = actual_lots * LOT_SIZE
        gross_buy = actual_entry * shares
        gross_sell = actual_exit * shares
        fee_idr = round(gross_buy * buy_fee_pct + gross_sell * sell_fee_pct, 2)
        net_pnl = round((gross_sell - gross_buy) - fee_idr, 2)
        net_ret_pct = round((net_pnl / gross_buy) * 100.0, 3) if gross_buy > 0 else 0.0
        ts = now_wib().isoformat()

        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO real_fills (
                    pick_id, trade_date, symbol, actual_entry, actual_exit,
                    actual_lots, actual_fee_idr, actual_net_pnl_idr,
                    actual_net_return_pct, notes, logged_at_wib
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    pick_id,
                    trade_date,
                    symbol.strip().upper(),
                    actual_entry,
                    actual_exit,
                    actual_lots,
                    fee_idr,
                    net_pnl,
                    net_ret_pct,
                    notes.strip(),
                    ts,
                ),
            )
            fill_id = int(cur.lastrowid)
        return {
            "fill_id": fill_id,
            "pick_id": pick_id,
            "trade_date": trade_date,
            "symbol": symbol.strip().upper(),
            "actual_entry": actual_entry,
            "actual_exit": actual_exit,
            "actual_lots": actual_lots,
            "actual_fee_idr": fee_idr,
            "actual_net_pnl_idr": net_pnl,
            "actual_net_return_pct": net_ret_pct,
            "notes": notes.strip(),
            "logged_at_wib": ts,
        }

    def list_real_fills(self, limit: int = 100) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT f.*, g.status AS paper_status, g.fill_price AS paper_entry,
                       g.exit_price AS paper_exit, g.net_return_pct AS paper_net_return_pct,
                       g.net_pnl_idr AS paper_net_pnl_idr
                FROM real_fills f
                LEFT JOIN grades g ON g.pick_id = f.pick_id
                ORDER BY f.trade_date DESC, f.fill_id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]

    def save_backtest(
        self,
        *,
        mode: str,
        start_date: str,
        end_date: str,
        summary: dict[str, Any],
    ) -> int:
        ts = now_wib().isoformat()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO backtest_runs (created_at_wib, mode, start_date, end_date, summary_json)
                VALUES (?, ?, ?, ?, ?)
                """,
                (ts, mode, start_date, end_date, json.dumps(summary, ensure_ascii=False)),
            )
            return int(cur.lastrowid)

    def get_latest_backtest(self) -> Optional[dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM backtest_runs ORDER BY backtest_id DESC LIMIT 1"
            ).fetchone()
            if row is None:
                return None
            return {
                "backtest_id": row["backtest_id"],
                "created_at_wib": row["created_at_wib"],
                "mode": row["mode"],
                "start_date": row["start_date"],
                "end_date": row["end_date"],
                "summary": json.loads(row["summary_json"]),
            }

    def compute_arena_scoreboard(
        self,
        *,
        evidence_tiers: tuple[str, ...] = ("LIVE_VALID",),
        starting_capital_idr: int = 1_500_000,
    ) -> dict[str, Any]:
        """Compute per-engine live accuracy, expectancy, fill rate, and equity curves."""
        placeholders = ",".join("?" for _ in evidence_tiers)
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT r.trade_date, r.evidence_tier, r.cash_mode,
                       p.pick_id, p.engine_name, p.rank, p.tier, p.symbol,
                       p.setup_type, p.lots, p.entry_high, p.stop_loss, p.tp1,
                       g.status, g.data_source, g.fill_price, g.exit_price,
                       g.net_return_pct, g.net_pnl_idr, g.same_bar_conflict,
                       g.arb_lock_warning, g.ihsg_intraday_return_pct
                FROM picks p
                JOIN runs r ON r.run_id = p.run_id
                JOIN grades g ON g.pick_id = p.pick_id
                WHERE r.evidence_tier IN ({placeholders})
                  AND p.tier IN ('PRIMARY', 'SHADOW_CASH')
                  AND g.status != 'NO_DATA'
                ORDER BY r.trade_date ASC, p.pick_id ASC
                """,
                evidence_tiers,
            ).fetchall()

        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in rows:
            item = dict(r)
            bucket = (
                f"{item['engine_name']} (SHADOW_CASH)"
                if item["tier"] == "SHADOW_CASH"
                else item["engine_name"]
            )
            grouped[bucket].append(item)

        leaderboard: list[dict[str, Any]] = []
        equity_curves: dict[str, list[dict[str, Any]]] = {}

        for engine_label, items in sorted(grouped.items()):
            total = len(items)
            missed_gap = sum(1 for x in items if x["status"] == "MISSED_GAP_UP")
            missed_other = sum(1 for x in items if x["status"] == "MISSED_NO_TOUCH")
            filled = [x for x in items if x["status"] not in ("MISSED_GAP_UP", "MISSED_NO_TOUCH")]
            n_filled = len(filled)

            wins = [x for x in filled if x["net_pnl_idr"] > 0]
            losses = [x for x in filled if x["net_pnl_idr"] <= 0]
            gross_win = sum(x["net_pnl_idr"] for x in wins)
            gross_loss = abs(sum(x["net_pnl_idr"] for x in losses))
            profit_factor = round(gross_win / gross_loss, 2) if gross_loss > 0 else (99.0 if gross_win > 0 else 0.0)

            cum_pnl = round(sum(x["net_pnl_idr"] for x in filled), 2)
            avg_net_ret = round(sum(x["net_return_pct"] for x in filled) / n_filled, 2) if n_filled else 0.0
            win_rate = round((len(wins) / n_filled) * 100.0, 1) if n_filled else 0.0
            fill_rate = round((n_filled / total) * 100.0, 1) if total else 0.0

            alphas = [
                x["net_return_pct"] - x["ihsg_intraday_return_pct"]
                for x in filled
                if x["ihsg_intraday_return_pct"] is not None
            ]
            avg_alpha = round(sum(alphas) / len(alphas), 2) if alphas else None

            # Daily equity curve & max drawdown
            daily_pnl: dict[str, float] = defaultdict(float)
            for x in filled:
                daily_pnl[x["trade_date"]] += x["net_pnl_idr"]

            eq = float(starting_capital_idr)
            peak = eq
            max_dd_pct = 0.0
            curve: list[dict[str, Any]] = []
            for d_str in sorted(daily_pnl):
                eq += daily_pnl[d_str]
                peak = max(peak, eq)
                dd = ((peak - eq) / peak) * 100.0 if peak > 0 else 0.0
                max_dd_pct = max(max_dd_pct, dd)
                curve.append(
                    {
                        "date": d_str,
                        "equity_idr": round(eq, 2),
                        "daily_pnl_idr": round(daily_pnl[d_str], 2),
                    }
                )

            equity_curves[engine_label] = curve
            leaderboard.append(
                {
                    "engine": engine_label,
                    "total_picks": total,
                    "filled_picks": n_filled,
                    "missed_gap_up": missed_gap,
                    "missed_no_touch": missed_other,
                    "fill_rate_pct": fill_rate,
                    "wins": len(wins),
                    "losses": len(losses),
                    "win_rate_pct": win_rate,
                    "avg_net_return_pct": avg_net_ret,
                    "profit_factor": profit_factor,
                    "cumulative_pnl_idr": cum_pnl,
                    "max_drawdown_pct": round(max_dd_pct, 2),
                    "avg_alpha_vs_ihsg_pct": avg_alpha,
                    "same_bar_conflicts": sum(int(x["same_bar_conflict"]) for x in filled),
                }
            )

        leaderboard.sort(
            key=lambda row: (row["cumulative_pnl_idr"], row["win_rate_pct"]),
            reverse=True,
        )

        # Recent graded trades feed
        recent_trades = [dict(r) for r in reversed(rows[-40:])]

        return {
            "evidence_tiers": list(evidence_tiers),
            "starting_capital_idr": starting_capital_idr,
            "leaderboard": leaderboard,
            "equity_curves": equity_curves,
            "recent_trades": recent_trades,
        }
