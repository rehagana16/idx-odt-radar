"""Overnight global macro, FX, and commodity lead-lag provider for 08:00 WIB IDX regime."""

from __future__ import annotations

from datetime import datetime
from typing import Optional

from idx_odt_radar.market.calendar import now_wib
from idx_odt_radar.models import DailyBar, MacroSnapshot
from idx_odt_radar.providers.yahoo import YahooChartProvider

MACRO_TICKERS: dict[str, str] = {
    "EIDO": "EIDO",
    "IHSG": "^JKSE",
    "SP500": "^GSPC",
    "NASDAQ": "^IXIC",
    "VIX": "^VIX",
    "USDIDR": "IDR=X",
    "GOLD": "GC=F",
    "OIL": "BZ=F",
    "COPPER": "HG=F",
    "COAL_BTU": "BTU",
    "COAL_WHC": "WHC.AX",
    "BTC": "BTC-USD",
}


def _last_return_pct(bars: list[DailyBar]) -> Optional[float]:
    if len(bars) < 2:
        return None
    prev_close = bars[-2].close
    last_close = bars[-1].close
    if prev_close <= 0:
        return None
    return round(((last_close - prev_close) / prev_close) * 100.0, 2)


def build_macro_snapshot(
    returns_pct: dict[str, Optional[float]],
    *,
    observed_at: datetime | None = None,
) -> MacroSnapshot:
    eido = returns_pct.get("EIDO")
    sp500 = returns_pct.get("SP500")
    nasdaq = returns_pct.get("NASDAQ")
    vix = returns_pct.get("VIX")
    usdidr = returns_pct.get("USDIDR")
    ihsg = returns_pct.get("IHSG")
    gold = returns_pct.get("GOLD")
    oil = returns_pct.get("OIL")
    copper = returns_pct.get("COPPER")
    btc = returns_pct.get("BTC")

    coal_vals = [v for v in (returns_pct.get("COAL_BTU"), returns_pct.get("COAL_WHC")) if v is not None]
    coal = round(sum(coal_vals) / len(coal_vals), 2) if coal_vals else None

    regime, reason = classify_macro_regime(
        eido=eido,
        sp500=sp500,
        vix=vix,
        usdidr=usdidr,
        ihsg=ihsg,
    )
    sector_tailwinds = compute_sector_tailwinds(
        eido=eido,
        sp500=sp500,
        nasdaq=nasdaq,
        usdidr=usdidr,
        gold=gold,
        oil=oil,
        copper=copper,
        coal=coal,
        btc=btc,
    )

    return MacroSnapshot(
        observed_at_wib=observed_at or now_wib(),
        regime=regime,
        regime_reason=reason,
        eido_ret_pct=eido,
        sp500_ret_pct=sp500,
        nasdaq_ret_pct=nasdaq,
        vix_chg_pct=vix,
        usdidr_chg_pct=usdidr,
        ihsg_prev_ret_pct=ihsg,
        gold_ret_pct=gold,
        oil_ret_pct=oil,
        copper_ret_pct=copper,
        coal_ret_pct=coal,
        btc_ret_pct=btc,
        sector_tailwinds=sector_tailwinds,
    )


def classify_macro_regime(
    *,
    eido: Optional[float],
    sp500: Optional[float],
    vix: Optional[float],
    usdidr: Optional[float],
    ihsg: Optional[float],
) -> tuple[str, str]:
    """Classify overnight macro weather into RISK_ON, NEUTRAL, CAUTIOUS, or CRASH_CASH."""
    severe_triggers: list[str] = []
    if eido is not None and eido <= -2.5:
        severe_triggers.append(f"EIDO plunged {eido:+.2f}%")
    if sp500 is not None and sp500 <= -2.2:
        severe_triggers.append(f"S&P 500 dropped {sp500:+.2f}%")
    if vix is not None and vix >= 22.0:
        severe_triggers.append(f"VIX spiked {vix:+.1f}%")
    if usdidr is not None and usdidr >= 1.2:
        severe_triggers.append(f"IDR weakened sharply ({usdidr:+.2f}%)")
    if ihsg is not None and ihsg <= -2.5:
        severe_triggers.append(f"IHSG prior close crashed {ihsg:+.2f}%")

    # Hard CRASH_CASH gate: 2+ severe macro shocks OR extreme EIDO crash <= -3.5%
    if len(severe_triggers) >= 2 or (eido is not None and eido <= -3.5):
        return "CRASH_CASH", "Severe overnight risk-off shock: " + "; ".join(severe_triggers)

    score = 0.0
    if eido is not None:
        score += max(-2.5, min(2.5, eido)) * 1.4
    if sp500 is not None:
        score += max(-2.5, min(2.5, sp500)) * 0.8
    if vix is not None:
        score -= max(-15.0, min(15.0, vix)) * 0.08
    if usdidr is not None:
        score -= max(-1.5, min(1.5, usdidr)) * 1.0

    if severe_triggers or score <= -1.2:
        msg = "; ".join(severe_triggers) if severe_triggers else f"Negative overnight tone (score {score:+.2f})"
        return "CAUTIOUS", msg
    if score >= 1.0:
        return "RISK_ON", f"Constructive overnight tailwind (score {score:+.2f})"
    return "NEUTRAL", f"Mixed overnight leads (score {score:+.2f})"


def compute_sector_tailwinds(
    *,
    eido: Optional[float],
    sp500: Optional[float],
    nasdaq: Optional[float],
    usdidr: Optional[float],
    gold: Optional[float],
    oil: Optional[float],
    copper: Optional[float],
    coal: Optional[float],
    btc: Optional[float],
) -> dict[str, float]:
    """Map overnight global/commodity moves into normalized IDX sector tailwind scores."""
    eido_v = eido or 0.0
    spx_v = sp500 or 0.0
    ndx_v = nasdaq or 0.0
    idr_v = usdidr or 0.0  # positive = weaker Rupiah (helps USD exporters, hurts banks/importers)
    gold_v = gold or 0.0
    oil_v = oil or 0.0
    copper_v = copper or 0.0
    coal_v = coal or 0.0
    btc_v = btc or 0.0

    raw = {
        "GOLD_METALS": 0.55 * gold_v + 0.35 * copper_v + 0.25 * idr_v,
        "COAL_ENERGY": 0.65 * coal_v + 0.20 * oil_v + 0.25 * idr_v,
        "OIL_GAS": 0.75 * oil_v + 0.20 * idr_v,
        "BANKS_FINANCE": 0.75 * eido_v + 0.25 * spx_v - 0.50 * idr_v,
        "TECH_DIGITAL": 0.55 * ndx_v + 0.25 * eido_v + 0.15 * btc_v,
        "TELCO_INFRA": 0.60 * eido_v + 0.20 * spx_v - 0.20 * idr_v,
        "CONSUMER_RETAIL": 0.50 * eido_v - 0.35 * idr_v,
        "PROPERTY_INDUSTRIAL": 0.50 * eido_v - 0.40 * idr_v,
        "PETROCHEM_RENEWABLE": 0.35 * eido_v + 0.25 * oil_v + 0.20 * spx_v,
        "AUTO_INDUSTRIAL": 0.45 * eido_v + 0.25 * spx_v - 0.25 * idr_v,
        "PLANTATION_CPO": 0.40 * oil_v + 0.35 * idr_v + 0.20 * eido_v,
        "HEALTHCARE": 0.35 * eido_v + 0.15 * spx_v,
        "OTHER": 0.45 * eido_v + 0.25 * spx_v,
    }
    return {k: round(max(-5.0, min(5.0, v)), 3) for k, v in raw.items()}


class MacroProvider:
    def __init__(self, yahoo: YahooChartProvider) -> None:
        self.yahoo = yahoo

    def fetch_snapshot(self, *, force_refresh: bool = False) -> MacroSnapshot:
        daily = self.yahoo.fetch_daily(
            MACRO_TICKERS,
            range_value="1mo",
            force_refresh=force_refresh,
        )
        returns_pct = {key: _last_return_pct(bars) for key, bars in daily.items()}
        return build_macro_snapshot(returns_pct)
