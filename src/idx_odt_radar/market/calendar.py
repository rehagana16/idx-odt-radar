"""Asia/Jakarta (WIB) IDX trading calendar, session cutoffs, and seal validation."""

from __future__ import annotations

import json
from datetime import date, datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from idx_odt_radar.config import DATA_DEFAULTS_DIR

WIB = ZoneInfo("Asia/Jakarta")

MORNING_WINDOW_START = time(5, 0)
MORNING_RUN_TIME = time(8, 0)
PRE_OPEN_CUTOFF = time(8, 45)
SESSION_OPEN = time(9, 0)
ENTRY_WINDOW_END = time(10, 30)
FORCE_EXIT_TIME = time(15, 50)
SESSION_CLOSE = time(16, 15)
EOD_GRADE_TIME = time(16, 30)


def now_wib() -> datetime:
    return datetime.now(WIB)


def ensure_wib(dt: datetime) -> datetime:
    if dt.tzinfo is None or dt.utcoffset() is None:
        return dt.replace(tzinfo=WIB)
    return dt.astimezone(WIB)


def load_holidays(data_dir: Path | None = None) -> frozenset[date]:
    holidays: set[date] = set()
    candidates = [DATA_DEFAULTS_DIR / "idx_holidays.json"]
    if data_dir is not None:
        candidates.append(data_dir / "idx_holidays.json")
    for path in candidates:
        if path.exists():
            payload = json.loads(path.read_text(encoding="utf-8"))
            for item in payload.get("holidays", []):
                try:
                    holidays.add(date.fromisoformat(str(item)))
                except ValueError:
                    continue
    return frozenset(holidays)


def is_trading_day(day: date, holidays: frozenset[date] = frozenset()) -> bool:
    return day.weekday() < 5 and day not in holidays


def is_pre_open_window(
    at: datetime,
    holidays: frozenset[date] = frozenset(),
) -> bool:
    """Return True only during today's IDX pre-open window (05:00-08:45 WIB on a trading day)."""
    local = ensure_wib(at)
    return is_trading_day(local.date(), holidays) and MORNING_WINDOW_START <= local.time() < PRE_OPEN_CUTOFF


def max_closed_trade_date(at: datetime) -> date:
    """Latest calendar date whose IDX cash session has already closed (16:15 WIB)."""
    local = ensure_wib(at)
    if local.time() >= SESSION_CLOSE:
        return local.date()
    return local.date() - timedelta(days=1)


def next_trading_day(day: date, holidays: frozenset[date] = frozenset()) -> date:
    candidate = day + timedelta(days=1)
    while not is_trading_day(candidate, holidays):
        candidate += timedelta(days=1)
    return candidate


def prev_trading_day(day: date, holidays: frozenset[date] = frozenset()) -> date:
    candidate = day - timedelta(days=1)
    while not is_trading_day(candidate, holidays):
        candidate -= timedelta(days=1)
    return candidate


def resolve_target_trade_date(
    at: datetime,
    holidays: frozenset[date] = frozenset(),
) -> date:
    """Resolve which IDX trading session a run at ``at`` targets.

    - Before 16:15 WIB on a trading day -> today's session.
    - At/after 16:15 WIB on a trading day, or on weekend/holiday -> next trading day.
    """
    local = ensure_wib(at)
    today = local.date()
    if is_trading_day(today, holidays) and local.time() < SESSION_CLOSE:
        return today
    return next_trading_day(today, holidays)


def classify_evidence_tier(
    trade_date: date,
    sealed_at: datetime,
    *,
    is_sample: bool = False,
) -> str:
    """Classify run evidence honesty strictly by IDX 08:45 WIB pre-opening cutoff."""
    if is_sample:
        return "SAMPLE"
    local = ensure_wib(sealed_at)
    cutoff = datetime.combine(trade_date, PRE_OPEN_CUTOFF, tzinfo=WIB)
    if local < cutoff:
        return "LIVE_VALID"
    return "LATE_AFTER_OPEN"
