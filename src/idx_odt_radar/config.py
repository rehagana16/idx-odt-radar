from __future__ import annotations

from pathlib import Path
from typing import Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


PACKAGE_ROOT = Path(__file__).resolve().parent
DATA_DEFAULTS_DIR = PACKAGE_ROOT / "data_defaults"
SAMPLE_DATA_DIR = PACKAGE_ROOT / "sample_data"
WEB_STATIC_DIR = PACKAGE_ROOT / "web" / "static"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    project_root: Path = Field(default_factory=lambda: Path.cwd())
    data_dir: Path = Field(default=Path("data"), alias="ODT_DATA_DIR")
    cache_dir: Path = Field(default=Path(".cache"), alias="ODT_CACHE_DIR")
    db_path: Path = Field(default=Path("data/odt_ledger.db"), alias="ODT_DB_PATH")
    models_dir: Path = Field(default=Path("data/models"), alias="ODT_MODELS_DIR")
    broker_summary_dir: Path = Field(
        default=Path("data/broker_summary"), alias="ODT_BROKER_SUMMARY_DIR"
    )

    gemini_api_key: Optional[str] = Field(default=None, alias="GEMINI_API_KEY")
    gemini_model: str = Field(default="gemini-2.5-flash", alias="ODT_GEMINI_MODEL")

    capital_idr: int = Field(default=1_500_000, alias="ODT_CAPITAL_IDR")
    min_price_idr: float = Field(default=50.0, alias="ODT_MIN_PRICE_IDR")
    max_price_idr: float = Field(default=5_000.0, alias="ODT_MAX_PRICE_IDR")
    min_turnover_idr: float = Field(default=5_000_000_000.0, alias="ODT_MIN_TURNOVER_IDR")
    max_risk_per_trade_pct: float = Field(default=0.04, alias="ODT_MAX_RISK_PER_TRADE_PCT")

    buy_fee_pct: float = Field(default=0.0015, alias="ODT_BUY_FEE_PCT")
    sell_fee_pct: float = Field(default=0.0025, alias="ODT_SELL_FEE_PCT")
    slippage_ticks: int = Field(default=1, alias="ODT_SLIPPAGE_TICKS")
    min_net_rr: float = Field(default=1.3, alias="ODT_MIN_NET_RR")

    max_primary_picks: int = Field(default=3, alias="ODT_MAX_PRIMARY_PICKS")
    max_backup_picks: int = Field(default=2, alias="ODT_MAX_BACKUP_PICKS")
    arb_override_pct: Optional[float] = Field(default=None, alias="ODT_ARB_OVERRIDE_PCT")

    yahoo_max_workers: int = Field(default=10, alias="ODT_YAHOO_MAX_WORKERS")
    yahoo_timeout_seconds: int = Field(default=15, alias="ODT_YAHOO_TIMEOUT_SECONDS")
    max_universe_candidates: int = Field(default=180, alias="ODT_MAX_UNIVERSE_CANDIDATES")

    host: str = Field(default="0.0.0.0", alias="ODT_HOST")
    port: int = Field(default=8030, alias="ODT_PORT")
    enable_scheduler: bool = Field(default=True, alias="ODT_ENABLE_SCHEDULER")

    @property
    def round_trip_fee_pct(self) -> float:
        return self.buy_fee_pct + self.sell_fee_pct

    def resolve_path(self, path: Path) -> Path:
        return path if path.is_absolute() else (self.project_root / path).resolve()

    @property
    def resolved_data_dir(self) -> Path:
        return self.resolve_path(self.data_dir)

    @property
    def resolved_cache_dir(self) -> Path:
        return self.resolve_path(self.cache_dir)

    @property
    def resolved_db_path(self) -> Path:
        return self.resolve_path(self.db_path)

    @property
    def resolved_models_dir(self) -> Path:
        return self.resolve_path(self.models_dir)

    @property
    def resolved_broker_summary_dir(self) -> Path:
        return self.resolve_path(self.broker_summary_dir)


def load_settings(**overrides) -> Settings:
    return Settings(**overrides)
