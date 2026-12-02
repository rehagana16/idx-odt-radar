from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import date, datetime
from typing import Any, Optional


@dataclass(frozen=True)
class StockInfo:
    symbol: str
    name: str
    sector: str = "OTHER"
    board: str = "UNKNOWN"
    is_fca: bool = False

    @property
    def yahoo_ticker(self) -> str:
        if self.symbol == "IHSG":
            return "^JKSE"
        return f"{self.symbol}.JK"


@dataclass(frozen=True)
class DailyBar:
    symbol: str
    date: date
    open: float
    high: float
    low: float
    close: float
    volume: int


@dataclass(frozen=True)
class IntradayBar:
    symbol: str
    timestamp: datetime  # timezone-aware Asia/Jakarta
    open: float
    high: float
    low: float
    close: float
    volume: int


@dataclass(frozen=True)
class NewsItem:
    title: str
    source: str
    published_at: datetime
    url: str
    summary: str = ""
    matched_symbols: tuple[str, ...] = ()
    risk_flags: tuple[str, ...] = ()
    catalyst_flags: tuple[str, ...] = ()


@dataclass(frozen=True)
class BrokerFlowSummary:
    symbol: str
    trade_date: date
    top3_buy_concentration: float  # 0..1
    top3_sell_concentration: float  # 0..1
    net_top3_ratio: float  # positive = accumulation, negative = distribution
    net_foreign_idr: float
    total_value_idr: float
    label: str  # BIG_ACC | SMALL_ACC | NEUTRAL | SMALL_DIST | BIG_DIST


@dataclass(frozen=True)
class MacroSnapshot:
    observed_at_wib: datetime
    regime: str  # RISK_ON | NEUTRAL | CAUTIOUS | CRASH_CASH
    regime_reason: str
    eido_ret_pct: Optional[float] = None
    sp500_ret_pct: Optional[float] = None
    nasdaq_ret_pct: Optional[float] = None
    vix_chg_pct: Optional[float] = None
    usdidr_chg_pct: Optional[float] = None
    ihsg_prev_ret_pct: Optional[float] = None
    gold_ret_pct: Optional[float] = None
    oil_ret_pct: Optional[float] = None
    copper_ret_pct: Optional[float] = None
    coal_ret_pct: Optional[float] = None
    btc_ret_pct: Optional[float] = None
    sector_tailwinds: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["observed_at_wib"] = self.observed_at_wib.isoformat()
        return payload


@dataclass(frozen=True)
class StockFeatureRow:
    symbol: str
    name: str
    sector: str
    as_of_date: date
    last_close: float
    avg_turnover_20d: float
    ret_1d: float
    ret_2d: float
    ret_3d: float
    ret_5d: float
    ret_10d: float
    ret_20d: float
    rs_vs_ihsg_5d: float
    clv_0: float
    clv_1: float
    clv_3d_mean: float
    body_to_range: float
    upper_wick_ratio: float
    lower_wick_ratio: float
    atr_14: float
    natr_14: float
    parkinson_vol_10: float
    range_to_atr: float
    is_nr7: int
    is_nr4: int
    is_inside_day: int
    bb_width_pctile: float
    keltner_squeeze_days: int
    rvol_20: float
    rvol_5: float
    obv_zscore_10: float
    amihud_illiq: float
    rsi_2: float
    rsi_14: float
    bb_pct_b: float
    dist_ema9_pct: float
    dist_ema21_pct: float
    dist_sma50_pct: float
    dist_high_20d_pct: float
    ema9_above_ema21: int
    last_hour_ret: float
    last_hour_vol_share: float
    close_vs_vwap_pct: float
    day_of_week: int
    sector_tailwind: float
    eido_ret_pct: float
    sp500_ret_pct: float
    vix_chg_pct: float
    usdidr_chg_pct: float
    broker_acc_score: float
    prev_high: float
    prev_low: float
    recent_low_5d: float
    recent_high_20d: float
    has_5m_microstructure: bool = False
    news_catalyst_score: float = 0.0
    news_risk_flags: tuple[str, ...] = ()
    news_headlines: tuple[str, ...] = ()

    def ml_vector(self) -> dict[str, float]:
        return {
            "ret_1d": self.ret_1d,
            "ret_2d": self.ret_2d,
            "ret_3d": self.ret_3d,
            "ret_5d": self.ret_5d,
            "ret_10d": self.ret_10d,
            "ret_20d": self.ret_20d,
            "rs_vs_ihsg_5d": self.rs_vs_ihsg_5d,
            "clv_0": self.clv_0,
            "clv_1": self.clv_1,
            "clv_3d_mean": self.clv_3d_mean,
            "body_to_range": self.body_to_range,
            "upper_wick_ratio": self.upper_wick_ratio,
            "lower_wick_ratio": self.lower_wick_ratio,
            "natr_14": self.natr_14,
            "parkinson_vol_10": self.parkinson_vol_10,
            "range_to_atr": self.range_to_atr,
            "is_nr7": float(self.is_nr7),
            "is_nr4": float(self.is_nr4),
            "is_inside_day": float(self.is_inside_day),
            "bb_width_pctile": self.bb_width_pctile,
            "keltner_squeeze_days": float(self.keltner_squeeze_days),
            "rvol_20": self.rvol_20,
            "rvol_5": self.rvol_5,
            "obv_zscore_10": self.obv_zscore_10,
            "amihud_illiq": self.amihud_illiq,
            "rsi_2": self.rsi_2,
            "rsi_14": self.rsi_14,
            "bb_pct_b": self.bb_pct_b,
            "dist_ema9_pct": self.dist_ema9_pct,
            "dist_ema21_pct": self.dist_ema21_pct,
            "dist_sma50_pct": self.dist_sma50_pct,
            "dist_high_20d_pct": self.dist_high_20d_pct,
            "ema9_above_ema21": float(self.ema9_above_ema21),
            "last_hour_ret": self.last_hour_ret,
            "last_hour_vol_share": self.last_hour_vol_share,
            "close_vs_vwap_pct": self.close_vs_vwap_pct,
            "day_of_week": float(self.day_of_week),
            "sector_tailwind": self.sector_tailwind,
            "eido_ret_pct": self.eido_ret_pct,
            "sp500_ret_pct": self.sp500_ret_pct,
            "vix_chg_pct": self.vix_chg_pct,
            "usdidr_chg_pct": self.usdidr_chg_pct,
            "broker_acc_score": self.broker_acc_score,
        }


@dataclass(frozen=True)
class TradePlan:
    symbol: str
    reference_close: float
    entry_low: float
    entry_high: float
    stop_loss: float
    tp1: float
    tp2: float
    time_stop: str
    lots: int
    estimated_cost_idr: float
    max_loss_idr: float
    expected_gain_tp1_idr: float
    fee_drag_idr: float
    net_rr_tp1: float
    ara_limit: float
    arb_limit: float
    affordable: bool


@dataclass(frozen=True)
class EnginePick:
    engine_name: str
    rank: int
    tier: str  # PRIMARY | BACKUP | SHADOW_CASH
    symbol: str
    name: str
    sector: str
    setup_type: str
    score: float
    win_prob: Optional[float]
    plan: TradePlan
    thesis: str
    drivers: tuple[str, ...] = ()
    catalyst_tag: str = "TECHNICAL"
    invalidation: str = ""
    news_headlines: tuple[str, ...] = ()
    veto_notes: str = ""

    def to_rationale_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "sector": self.sector,
            "thesis": self.thesis,
            "drivers": list(self.drivers),
            "catalyst_tag": self.catalyst_tag,
            "invalidation": self.invalidation,
            "news_headlines": list(self.news_headlines),
            "veto_notes": self.veto_notes,
            "reference_close": self.plan.reference_close,
            "estimated_cost_idr": self.plan.estimated_cost_idr,
            "max_loss_idr": self.plan.max_loss_idr,
            "expected_gain_tp1_idr": self.plan.expected_gain_tp1_idr,
            "fee_drag_idr": self.plan.fee_drag_idr,
            "net_rr_tp1": self.plan.net_rr_tp1,
            "ara_limit": self.plan.ara_limit,
            "arb_limit": self.plan.arb_limit,
            "time_stop": self.plan.time_stop,
        }


@dataclass(frozen=True)
class GradeOutcome:
    pick_id: int
    symbol: str
    engine_name: str
    status: str  # WIN_TP2 | WIN_TP1 | WIN_TIME | LOSS_SL | LOSS_TIME | MISSED_GAP_UP | MISSED_NO_TOUCH | NO_DATA
    data_source: str  # 5M_INTRADAY | DAILY_FALLBACK
    fill_price: Optional[float]
    fill_time_wib: Optional[str]
    exit_price: Optional[float]
    exit_time_wib: Optional[str]
    gross_return_pct: float
    net_return_pct: float
    net_pnl_idr: float
    same_bar_conflict: bool = False
    arb_lock_warning: bool = False
    tp2_reached: bool = False
    ihsg_intraday_return_pct: Optional[float] = None
    intraday_path: tuple[dict[str, Any], ...] = ()
