"""APScheduler background job runner pinned to Asia/Jakarta (08:00 WIB & 16:30 WIB)."""

from __future__ import annotations

import logging
import threading
from typing import Any

from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.cron import CronTrigger

from idx_odt_radar.config import Settings
from idx_odt_radar.market.calendar import WIB, is_trading_day, load_holidays, now_wib
from idx_odt_radar.pipeline import run_eod_grading, run_morning_brief

logger = logging.getLogger("idx_odt_radar.scheduler")


class OdtScheduler:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.scheduler = BackgroundScheduler(timezone=WIB)
        self._lock = threading.Lock()
        self.last_morning_status: dict[str, Any] = {"state": "idle"}
        self.last_eod_status: dict[str, Any] = {"state": "idle"}

    def start(self) -> None:
        self.scheduler.add_job(
            self._scheduled_morning,
            CronTrigger(day_of_week="mon-fri", hour=8, minute=0, timezone=WIB),
            id="morning_0800_wib",
            replace_existing=True,
            misfire_grace_time=1200,
        )
        self.scheduler.add_job(
            self._scheduled_eod,
            CronTrigger(day_of_week="mon-fri", hour=16, minute=30, timezone=WIB),
            id="eod_1630_wib",
            replace_existing=True,
            misfire_grace_time=1800,
        )
        self.scheduler.add_job(
            self._scheduled_eod,
            CronTrigger(day_of_week="mon-fri", hour=17, minute=0, timezone=WIB),
            id="eod_retry_1700_wib",
            replace_existing=True,
            misfire_grace_time=1800,
        )
        self.scheduler.start()
        logger.info("IDX ODT WIB scheduler started (08:00 morning scan, 16:30/17:00 EOD grading).")

    def stop(self) -> None:
        if self.scheduler.running:
            self.scheduler.shutdown(wait=False)

    def _scheduled_morning(self) -> None:
        holidays = load_holidays(self.settings.resolved_data_dir)
        today = now_wib().date()
        if not is_trading_day(today, holidays):
            self.last_morning_status = {"state": "skipped_holiday", "date": today.isoformat()}
            return
        self.trigger_morning_now(sample=False)

    def _scheduled_eod(self) -> None:
        holidays = load_holidays(self.settings.resolved_data_dir)
        today = now_wib().date()
        if not is_trading_day(today, holidays):
            self.last_eod_status = {"state": "skipped_holiday", "date": today.isoformat()}
            return
        self.trigger_eod_now(sample=False)

    def trigger_morning_now(self, *, sample: bool = False, disable_ai: bool = False) -> dict[str, Any]:
        if not self._lock.acquire(blocking=False):
            return {"status": "busy", "message": "Another pipeline job is already running."}
        try:
            self.last_morning_status = {"state": "running", "started_at": now_wib().isoformat()}
            res = run_morning_brief(self.settings, sample=sample, disable_ai=disable_ai, force_refresh=not sample)
            self.last_morning_status = {
                "state": "ok",
                "finished_at": now_wib().isoformat(),
                "run_id": res["run_id"],
                "trade_date": res["trade_date"],
                "evidence_tier": res["evidence_tier"],
            }
            return res
        except Exception as exc:
            self.last_morning_status = {"state": "error", "error": str(exc), "at": now_wib().isoformat()}
            raise
        finally:
            self._lock.release()

    def trigger_eod_now(self, *, sample: bool = False) -> dict[str, Any]:
        if not self._lock.acquire(blocking=False):
            return {"status": "busy", "message": "Another pipeline job is already running."}
        try:
            self.last_eod_status = {"state": "running", "started_at": now_wib().isoformat()}
            res = run_eod_grading(self.settings, sample=sample)
            self.last_eod_status = {
                "state": "ok",
                "finished_at": now_wib().isoformat(),
                **res,
            }
            return res
        except Exception as exc:
            self.last_eod_status = {"state": "error", "error": str(exc), "at": now_wib().isoformat()}
            raise
        finally:
            self._lock.release()

    def status_snapshot(self) -> dict[str, Any]:
        jobs = []
        if self.scheduler.running:
            for job in self.scheduler.get_jobs():
                jobs.append(
                    {
                        "id": job.id,
                        "next_run_wib": job.next_run_time.isoformat() if job.next_run_time else None,
                    }
                )
        return {
            "running": self.scheduler.running,
            "busy": self._lock.locked(),
            "jobs": jobs,
            "last_morning": self.last_morning_status,
            "last_eod": self.last_eod_status,
        }
