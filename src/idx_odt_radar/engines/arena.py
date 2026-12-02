"""Multi-engine prediction arena orchestrator and ensemble consensus builder."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace
from datetime import date
from typing import Callable, Optional

from idx_odt_radar.config import Settings
from idx_odt_radar.engines.gemini_overlay import (
    GeminiArenaResponse,
    GeminiOverlayResult,
    run_gemini_overlay,
)
from idx_odt_radar.engines.ml_ranker import MLModelSummary, run_ml_ranker
from idx_odt_radar.engines.quant_strategies import (
    run_quant_breakout,
    run_quant_macro,
    run_quant_reversion,
    run_quant_squeeze,
)
from idx_odt_radar.engines.trade_plan import build_trade_plan
from idx_odt_radar.models import (
    DailyBar,
    EnginePick,
    MacroSnapshot,
    NewsItem,
    StockFeatureRow,
    StockInfo,
)

ENGINE_WEIGHTS: dict[str, float] = {
    "quant_breakout_v1": 1.05,
    "quant_squeeze_v1": 1.00,
    "quant_reversion_v1": 0.90,
    "quant_macro_v1": 0.95,
    "ml_lgbm_v1": 1.25,
}


@dataclass(frozen=True)
class ArenaOutput:
    trade_date: date
    macro: MacroSnapshot
    cash_mode: bool
    active_engine: str
    market_summary: str
    ml_summary: MLModelSummary
    gemini_status: str
    vetoed: list[dict[str, str]]
    picks_by_engine: dict[str, list[EnginePick]]

    @property
    def all_picks(self) -> list[EnginePick]:
        out: list[EnginePick] = []
        for picks in self.picks_by_engine.values():
            out.extend(picks)
        return out


def build_ensemble_picks(
    engine_picks: dict[str, list[EnginePick]],
    features_by_symbol: dict[str, StockFeatureRow],
    trade_date: date,
    settings: Settings,
    *,
    cash_mode: bool,
) -> list[EnginePick]:
    """Combine independent Quant + ML engines via rank-weighted confluence scoring."""
    symbol_hits: dict[str, list[EnginePick]] = defaultdict(list)
    for engine_name, picks in engine_picks.items():
        if engine_name not in ENGINE_WEIGHTS:
            continue
        for pick in picks:
            symbol_hits[pick.symbol].append(pick)

    scored: list[tuple[float, str, list[EnginePick]]] = []
    for sym, hits in symbol_hits.items():
        total = 0.0
        for hit in hits:
            weight = ENGINE_WEIGHTS.get(hit.engine_name, 1.0)
            rank_bonus = max(0.2, 1.15 - (hit.rank - 1) * 0.18)
            total += (hit.score * 0.6 + 25.0 * rank_bonus) * weight
        # Multi-engine confluence bonus
        confluence_bonus = (len(hits) - 1) * 14.0
        final_score = min(99.0, (total / max(1.0, len(hits) * 0.85)) + confluence_bonus)
        scored.append((final_score, sym, hits))

    scored.sort(key=lambda item: item[0], reverse=True)
    results: list[EnginePick] = []
    limit = settings.max_primary_picks + settings.max_backup_picks

    for score, sym, hits in scored:
        if len(results) >= limit:
            break
        feat = features_by_symbol.get(sym)
        if feat is None:
            continue
        best_hit = max(hits, key=lambda h: h.score)
        plan = build_trade_plan(feat, best_hit.setup_type, trade_date, settings)
        if plan is None:
            continue
        rank = len(results) + 1
        if cash_mode:
            tier = "SHADOW_CASH"
        else:
            tier = "PRIMARY" if rank <= settings.max_primary_picks else "BACKUP"

        engine_names = sorted({h.engine_name for h in hits})
        ml_probs = [h.win_prob for h in hits if h.win_prob is not None]
        win_prob = ml_probs[0] if ml_probs else None

        drivers = [
            f"Confluence: {len(engine_names)} engine(s) ({', '.join(engine_names)})",
            *best_hit.drivers[:3],
        ]
        results.append(
            EnginePick(
                engine_name="ensemble_v1",
                rank=rank,
                tier=tier,
                symbol=sym,
                name=feat.name,
                sector=feat.sector,
                setup_type=best_hit.setup_type,
                score=round(score, 2),
                win_prob=win_prob,
                plan=plan,
                thesis=(
                    f"Consensus pick backed by {', '.join(engine_names)}. {best_hit.thesis}"
                ),
                drivers=tuple(drivers[:4]),
                catalyst_tag=best_hit.catalyst_tag,
                invalidation=best_hit.invalidation,
                news_headlines=feat.news_headlines,
            )
        )

    return results


def run_arena(
    features: list[StockFeatureRow],
    universe: list[StockInfo],
    daily_bars: dict[str, list[DailyBar]],
    ihsg_bars: list[DailyBar],
    macro: MacroSnapshot,
    news_items: list[NewsItem],
    trade_date: date,
    settings: Settings,
    *,
    disable_ai: bool = False,
    gemini_caller: Optional[Callable[[str, str, str], GeminiArenaResponse]] = None,
) -> ArenaOutput:
    """Execute all 4 Quant engines, Walk-Forward ML ranker, Ensemble, and optional Gemini AI overlay."""
    features_by_symbol = {r.symbol: r for r in features}

    picks_by_engine: dict[str, list[EnginePick]] = {
        "quant_breakout_v1": run_quant_breakout(features, macro, trade_date, settings),
        "quant_squeeze_v1": run_quant_squeeze(features, macro, trade_date, settings),
        "quant_reversion_v1": run_quant_reversion(features, macro, trade_date, settings),
        "quant_macro_v1": run_quant_macro(features, macro, trade_date, settings),
    }

    ml_picks, ml_summary = run_ml_ranker(
        features, universe, daily_bars, ihsg_bars, macro, trade_date, settings
    )
    picks_by_engine["ml_lgbm_v1"] = ml_picks

    cash_mode = macro.regime == "CRASH_CASH"

    ensemble_picks = build_ensemble_picks(
        picks_by_engine,
        features_by_symbol,
        trade_date,
        settings,
        cash_mode=cash_mode,
    )
    picks_by_engine["ensemble_v1"] = ensemble_picks

    # Pool all unique top candidates for Gemini AI catalyst & veto review
    candidate_pool: list[EnginePick] = []
    for key in (
        "ensemble_v1",
        "ml_lgbm_v1",
        "quant_breakout_v1",
        "quant_squeeze_v1",
        "quant_macro_v1",
        "quant_reversion_v1",
    ):
        candidate_pool.extend(picks_by_engine.get(key, []))

    gemini_res: GeminiOverlayResult = run_gemini_overlay(
        macro,
        candidate_pool,
        features_by_symbol,
        news_items,
        settings,
        disabled=disable_ai,
        caller=gemini_caller,
    )

    if gemini_res.used:
        picks_by_engine["gemini_ai_v1"] = gemini_res.picks
        active_engine = "gemini_ai_v1"
        cash_mode = gemini_res.call_cash_mode
        if cash_mode:
            # Ensure ensemble primary picks are also tagged SHADOW_CASH if AI escalated to CASH
            picks_by_engine["ensemble_v1"] = [
                replace(p, tier="SHADOW_CASH") for p in picks_by_engine["ensemble_v1"]
            ]
        market_summary = gemini_res.market_summary
    else:
        active_engine = "ensemble_v1"
        market_summary = macro.regime_reason

    return ArenaOutput(
        trade_date=trade_date,
        macro=macro,
        cash_mode=cash_mode,
        active_engine=active_engine,
        market_summary=market_summary,
        ml_summary=ml_summary,
        gemini_status=gemini_res.status,
        vetoed=gemini_res.vetoed,
        picks_by_engine=picks_by_engine,
    )
