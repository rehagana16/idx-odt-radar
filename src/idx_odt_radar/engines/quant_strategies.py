"""Four interpretable high-risk quantitative ODT strategies for the Accuracy Arena."""

from __future__ import annotations

from datetime import date

from idx_odt_radar.config import Settings
from idx_odt_radar.engines.trade_plan import build_trade_plan
from idx_odt_radar.models import EnginePick, MacroSnapshot, StockFeatureRow


def _hard_trap_flags(row: StockFeatureRow) -> bool:
    bad = {"UMA_WARNING", "SUSPENSION_RISK", "DISTRESSED_LEGAL"}
    return any(flag in bad for flag in row.news_risk_flags)


def _rank_to_picks(
    engine_name: str,
    setup_type: str,
    scored: list[tuple[float, StockFeatureRow, list[str], str]],
    trade_date: date,
    settings: Settings,
    *,
    tier_override: str | None = None,
) -> list[EnginePick]:
    scored.sort(key=lambda item: item[0], reverse=True)
    picks: list[EnginePick] = []
    limit = settings.max_primary_picks + settings.max_backup_picks
    for score, row, drivers, thesis in scored:
        if len(picks) >= limit:
            break
        plan = build_trade_plan(row, setup_type, trade_date, settings)
        if plan is None:
            continue
        rank = len(picks) + 1
        tier = tier_override or (
            "PRIMARY" if rank <= settings.max_primary_picks else "BACKUP"
        )
        catalyst_tag = (
            "NEWS_CATALYST"
            if row.news_catalyst_score > 0
            else ("MACRO_SECTOR" if row.sector_tailwind >= 0.8 else "TECHNICAL")
        )
        picks.append(
            EnginePick(
                engine_name=engine_name,
                rank=rank,
                tier=tier,
                symbol=row.symbol,
                name=row.name,
                sector=row.sector,
                setup_type=setup_type,
                score=round(score, 2),
                win_prob=None,
                plan=plan,
                thesis=thesis,
                drivers=tuple(drivers[:4]),
                catalyst_tag=catalyst_tag,
                invalidation=f"Cancel if gaps above Rp {plan.entry_high:,.0f} without pullback by 10:30 WIB, or breaks SL Rp {plan.stop_loss:,.0f}.",
                news_headlines=row.news_headlines,
            )
        )
    return picks


def run_quant_breakout(
    features: list[StockFeatureRow],
    macro: MacroSnapshot,
    trade_date: date,
    settings: Settings,
) -> list[EnginePick]:
    """Engine 1: High-CLV momentum, late-session buying surge, and RVOL breakout."""
    scored: list[tuple[float, StockFeatureRow, list[str], str]] = []
    for r in features:
        if _hard_trap_flags(r):
            continue
        # Avoid chasing prior-day ARA exhaustion (>14%) or dead flat volatility (<2%)
        if r.ret_1d > 0.14 or r.ret_1d < -0.02 or r.natr_14 < 0.020:
            continue
        if r.clv_0 < 0.35 or r.rvol_20 < 1.15:
            continue

        score = 40.0
        drivers: list[str] = []

        clv_pts = min(20.0, max(0.0, r.clv_0) * 20.0)
        score += clv_pts
        drivers.append(f"Strong close location CLV={r.clv_0:+.2f}")

        rvol_pts = min(18.0, (r.rvol_20 - 1.0) * 9.0)
        score += rvol_pts
        drivers.append(f"Volume surge RVOL20={r.rvol_20:.2f}x")

        if r.ema9_above_ema21:
            score += 7.0
            drivers.append("EMA9 > EMA21 uptrend")
        if r.dist_high_20d_pct >= -0.03:
            score += 8.0
            drivers.append(f"Pressing 20d high ({r.dist_high_20d_pct:+.1%})")
        if r.has_5m_microstructure and r.last_hour_ret > 0.005:
            score += min(10.0, r.last_hour_ret * 400.0)
            drivers.append(f"Late-session 5m surge {r.last_hour_ret:+.1%}")
        if r.rs_vs_ihsg_5d > 0.02:
            score += min(6.0, r.rs_vs_ihsg_5d * 80.0)
        if r.sector_tailwind > 0.5:
            score += min(5.0, r.sector_tailwind * 2.5)
        if r.broker_acc_score > 0.06:
            score += min(6.0, r.broker_acc_score * 25.0)
            drivers.append(f"Broker accumulation ({r.broker_acc_score:+.0%})")

        thesis = (
            f"Momentum continuation: closed near high (CLV {r.clv_0:+.2f}) on {r.rvol_20:.1f}x median volume "
            f"with {r.natr_14:.1%} daily volatility."
        )
        scored.append((min(99.0, score), r, drivers, thesis))

    return _rank_to_picks("quant_breakout_v1", "BREAKOUT_MOMENTUM", scored, trade_date, settings)


def run_quant_squeeze(
    features: list[StockFeatureRow],
    macro: MacroSnapshot,
    trade_date: date,
    settings: Settings,
) -> list[EnginePick]:
    """Engine 2: NR7 / Inside-Day / Bollinger-Keltner volatility compression coil."""
    scored: list[tuple[float, StockFeatureRow, list[str], str]] = []
    for r in features:
        if _hard_trap_flags(r):
            continue
        if r.natr_14 < 0.018:
            continue
        compressed = r.is_nr7 or r.is_inside_day or r.keltner_squeeze_days >= 2 or r.bb_width_pctile <= 0.30
        if not compressed:
            continue
        if r.clv_0 < -0.15:
            continue

        score = 42.0
        drivers: list[str] = []
        if r.is_nr7:
            score += 14.0
            drivers.append("NR7 narrowest 7-day range")
        elif r.is_nr4:
            score += 7.0
            drivers.append("NR4 tight range")
        if r.is_inside_day:
            score += 9.0
            drivers.append("Inside-day coil")
        if r.keltner_squeeze_days >= 2:
            score += min(14.0, r.keltner_squeeze_days * 3.5)
            drivers.append(f"BB-Keltner squeeze ({r.keltner_squeeze_days}d)")
        if r.bb_width_pctile <= 0.30:
            score += (0.30 - r.bb_width_pctile) * 35.0
            drivers.append(f"BB width {r.bb_width_pctile:.0%} pctile")
        if r.obv_zscore_10 > 0.3:
            score += min(10.0, r.obv_zscore_10 * 5.0)
            drivers.append(f"Stealth OBV accumulation (z={r.obv_zscore_10:+.1f})")
        if r.clv_0 > 0.25:
            score += r.clv_0 * 10.0
        if r.rs_vs_ihsg_5d > 0:
            score += min(6.0, r.rs_vs_ihsg_5d * 70.0)

        thesis = (
            f"Coiled volatility spring (NR7={r.is_nr7}, squeeze={r.keltner_squeeze_days}d, "
            f"BB pctile={r.bb_width_pctile:.0%}) poised for asymmetric intraday range expansion."
        )
        scored.append((min(99.0, score), r, drivers, thesis))

    return _rank_to_picks("quant_squeeze_v1", "VOLATILITY_SQUEEZE", scored, trade_date, settings)


def run_quant_reversion(
    features: list[StockFeatureRow],
    macro: MacroSnapshot,
    trade_date: date,
    settings: Settings,
) -> list[EnginePick]:
    """Engine 3: High-risk oversold RSI(2) panic flush + lower-wick rejection bounce."""
    scored: list[tuple[float, StockFeatureRow, list[str], str]] = []
    for r in features:
        if _hard_trap_flags(r):
            continue
        if r.rsi_2 > 22.0 or r.ret_3d >= -0.025:
            continue
        # Require either structural trend support or strong intraday lower-wick rejection
        if r.dist_sma50_pct < -0.18 and r.lower_wick_ratio < 0.35:
            continue

        score = 40.0
        drivers: list[str] = []
        rsi_pts = max(0.0, (25.0 - r.rsi_2) * 1.1)
        score += min(25.0, rsi_pts)
        drivers.append(f"Extreme oversold RSI(2)={r.rsi_2:.1f}")

        if r.lower_wick_ratio >= 0.30:
            score += min(16.0, r.lower_wick_ratio * 28.0)
            drivers.append(f"Lower-wick buyer defense ({r.lower_wick_ratio:.0%})")
        if r.bb_pct_b <= 0.15:
            score += 10.0
            drivers.append(f"Stretched at lower BB (%B={r.bb_pct_b:.2f})")
        if r.rvol_20 >= 1.2:
            score += min(8.0, (r.rvol_20 - 1.0) * 6.0)
            drivers.append(f"Capitulation volume RVOL={r.rvol_20:.1f}x")
        if r.dist_sma50_pct >= -0.03:
            score += 7.0
            drivers.append("Holding near SMA50 support")

        thesis = (
            f"Mean-reversion scalp: 3-day flush ({r.ret_3d:+.1%}) drove RSI(2) to {r.rsi_2:.1f} "
            f"with {r.lower_wick_ratio:.0%} lower-wick rejection."
        )
        scored.append((min(99.0, score), r, drivers, thesis))

    return _rank_to_picks("quant_reversion_v1", "OVERSOLD_REVERSAL", scored, trade_date, settings)


def run_quant_macro(
    features: list[StockFeatureRow],
    macro: MacroSnapshot,
    trade_date: date,
    settings: Settings,
) -> list[EnginePick]:
    """Engine 4: Overnight EIDO / Commodity sector rotation + news catalyst + optional broker flow."""
    scored: list[tuple[float, StockFeatureRow, list[str], str]] = []
    for r in features:
        if _hard_trap_flags(r):
            continue
        if r.sector_tailwind <= 0.15 and r.news_catalyst_score <= 0.0 and r.broker_acc_score <= 0.06:
            continue

        score = 38.0
        drivers: list[str] = []
        if r.sector_tailwind > 0.15:
            score += min(24.0, r.sector_tailwind * 11.0)
            drivers.append(f"{r.sector} overnight tailwind ({r.sector_tailwind:+.2f})")
        if r.news_catalyst_score > 0:
            score += min(16.0, r.news_catalyst_score * 8.0)
            drivers.append("Positive overnight Indonesian market news")
        if r.broker_acc_score > 0.06:
            score += min(15.0, r.broker_acc_score * 45.0)
            drivers.append(f"EOD broker accumulation ({r.broker_acc_score:+.0%})")
        if r.clv_0 > 0.2:
            score += r.clv_0 * 10.0
        if r.rvol_20 > 1.2:
            score += min(8.0, (r.rvol_20 - 1.0) * 5.0)
            drivers.append(f"Active turnover RVOL={r.rvol_20:.1f}x")
        if r.rs_vs_ihsg_5d > 0:
            score += min(6.0, r.rs_vs_ihsg_5d * 60.0)

        thesis = (
            f"Overnight macro/catalyst play in {r.sector} (sector tailwind {r.sector_tailwind:+.2f}, "
            f"news score {r.news_catalyst_score:+.1f})."
        )
        scored.append((min(99.0, score), r, drivers, thesis))

    return _rank_to_picks("quant_macro_v1", "MACRO_TAILWIND", scored, trade_date, settings)
