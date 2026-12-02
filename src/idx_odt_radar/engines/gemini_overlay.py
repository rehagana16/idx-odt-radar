"""Optional Gemini AI catalyst veto & Top-3 synthesis overlay for IDX ODT picks."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Callable, Optional

from pydantic import BaseModel, Field

from idx_odt_radar.config import Settings
from idx_odt_radar.models import EnginePick, MacroSnapshot, NewsItem, StockFeatureRow


class GeminiSelectedPick(BaseModel):
    symbol: str = Field(description="4-letter IDX ticker from the provided candidate list only.")
    tier: str = Field(description="PRIMARY (top 3) or BACKUP (next 2).")
    conviction: float = Field(ge=0.0, le=100.0, description="Conviction score 0 to 100.")
    catalyst_tag: str = Field(description="Short tag e.g. NEWS_CATALYST, COMMODITY_TAILWIND, MOMENTUM_COIL, REVERSAL.")
    thesis: str = Field(description="Concise 1-2 sentence high-conviction ODT rationale.")
    invalidation: str = Field(description="Exact invalidation / abort condition.")


class GeminiVetoedTicker(BaseModel):
    symbol: str
    reason: str


class GeminiArenaResponse(BaseModel):
    call_cash_mode: bool = Field(
        description="True ONLY if overnight macro shock warrants 0 live trades (still output top 3 shadow picks)."
    )
    market_summary: str = Field(description="2-sentence 08:00 WIB IDX pre-open tactical brief.")
    selected: list[GeminiSelectedPick] = Field(default_factory=list)
    vetoed: list[GeminiVetoedTicker] = Field(default_factory=list)


@dataclass(frozen=True)
class GeminiOverlayResult:
    used: bool
    status: str
    call_cash_mode: bool
    market_summary: str
    picks: list[EnginePick]
    vetoed: list[dict[str, str]]


def _build_prompt(
    macro: MacroSnapshot,
    candidates: list[EnginePick],
    features_by_symbol: dict[str, StockFeatureRow],
    news_items: list[NewsItem],
    settings: Settings,
) -> str:
    cand_payload = []
    for c in candidates[:15]:
        feat = features_by_symbol.get(c.symbol)
        cand_payload.append(
            {
                "symbol": c.symbol,
                "name": c.name,
                "sector": c.sector,
                "engine": c.engine_name,
                "setup_type": c.setup_type,
                "score": c.score,
                "win_prob": c.win_prob,
                "entry_zone": [c.plan.entry_low, c.plan.entry_high],
                "stop_loss": c.plan.stop_loss,
                "tp1": c.plan.tp1,
                "tp2": c.plan.tp2,
                "net_rr_tp1": c.plan.net_rr_tp1,
                "lots": c.plan.lots,
                "drivers": list(c.drivers),
                "news_risk_flags": list(feat.news_risk_flags) if feat else [],
                "matched_headlines": list(c.news_headlines[:3]),
            }
        )

    general_news = [
        {"source": n.source, "title": n.title, "symbols": list(n.matched_symbols), "risks": list(n.risk_flags)}
        for n in news_items[:20]
    ]

    prompt_data = {
        "mission": (
            "You are an aggressive yet disciplined IDX (Indonesia Stock Exchange) one-day-trade (BPJS/ODT) "
            "portfolio committee at 08:00 WIB before the 08:45 WIB pre-opening. "
            "Strict same-day exit by 15:50 WIB. Micro-budget Rp 1.5M (max Rp 5,000/share). "
            "Round-trip fee is 0.40% + 1 tick slippage."
        ),
        "rules": [
            "ONLY select symbols present in the candidate list below.",
            f"Select up to {settings.max_primary_picks} PRIMARY picks and {settings.max_backup_picks} BACKUP picks.",
            "VETO any ticker with UMA warning, suspension risk, dilutive rights issue (HMETD), PKPU/default, or earnings collapse.",
            "Favor confluence: multiple quant/ML engines agreeing + overnight commodity/EIDO tailwind + positive news catalyst.",
            "If macro regime is CRASH_CASH, set call_cash_mode=true, but still select top 3 PRIMARY shadow picks for scoreboard tracking.",
        ],
        "macro_snapshot": macro.to_dict(),
        "candidates": cand_payload,
        "recent_idx_news": general_news,
    }
    return json.dumps(prompt_data, ensure_ascii=False, indent=2)


def _default_gemini_caller(api_key: str, model: str, prompt: str) -> GeminiArenaResponse:
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model=model,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=GeminiArenaResponse,
            temperature=0.2,
        ),
    )
    raw = response.text or "{}"
    return GeminiArenaResponse.model_validate_json(raw)


def run_gemini_overlay(
    macro: MacroSnapshot,
    candidate_pool: list[EnginePick],
    features_by_symbol: dict[str, StockFeatureRow],
    news_items: list[NewsItem],
    settings: Settings,
    *,
    disabled: bool = False,
    caller: Optional[Callable[[str, str, str], GeminiArenaResponse]] = None,
) -> GeminiOverlayResult:
    """Run structured Gemini synthesis over top quant/ML candidates, gracefully falling back if unavailable."""
    if disabled:
        return GeminiOverlayResult(
            used=False,
            status="disabled_by_flag",
            call_cash_mode=macro.regime == "CRASH_CASH",
            market_summary=macro.regime_reason,
            picks=[],
            vetoed=[],
        )

    api_key = (settings.gemini_api_key or "").strip()
    if not api_key and caller is None:
        return GeminiOverlayResult(
            used=False,
            status="no_api_key_fallback_to_ensemble",
            call_cash_mode=macro.regime == "CRASH_CASH",
            market_summary=macro.regime_reason,
            picks=[],
            vetoed=[],
        )

    if not candidate_pool:
        return GeminiOverlayResult(
            used=False,
            status="no_candidates",
            call_cash_mode=True,
            market_summary="No eligible IDX setups passed liquidity, price, and net R:R gates.",
            picks=[],
            vetoed=[],
        )

    # Deduplicate candidate pool preserving highest score per symbol
    best_by_symbol: dict[str, EnginePick] = {}
    for pick in sorted(candidate_pool, key=lambda p: p.score, reverse=True):
        if pick.symbol not in best_by_symbol:
            best_by_symbol[pick.symbol] = pick
    deduped = list(best_by_symbol.values())[:15]

    prompt = _build_prompt(macro, deduped, features_by_symbol, news_items, settings)
    invoke = caller or _default_gemini_caller
    try:
        parsed = invoke(api_key, settings.gemini_model, prompt)
    except Exception as exc:
        return GeminiOverlayResult(
            used=False,
            status=f"gemini_error_fallback_to_ensemble: {type(exc).__name__}",
            call_cash_mode=macro.regime == "CRASH_CASH",
            market_summary=macro.regime_reason,
            picks=[],
            vetoed=[],
        )

    vetoed_map = {v.symbol.strip().upper(): v.reason for v in parsed.vetoed}
    seen: set[str] = set()
    ai_picks: list[EnginePick] = []
    max_total = settings.max_primary_picks + settings.max_backup_picks

    for sel in parsed.selected:
        sym = sel.symbol.strip().upper()
        if sym in seen or sym not in best_by_symbol or sym in vetoed_map:
            continue
        if len(ai_picks) >= max_total:
            break
        seen.add(sym)
        base = best_by_symbol[sym]
        rank = len(ai_picks) + 1
        tier = "PRIMARY" if rank <= settings.max_primary_picks else "BACKUP"
        if parsed.call_cash_mode or macro.regime == "CRASH_CASH":
            tier = "SHADOW_CASH"
        ai_picks.append(
            EnginePick(
                engine_name="gemini_ai_v1",
                rank=rank,
                tier=tier,
                symbol=base.symbol,
                name=base.name,
                sector=base.sector,
                setup_type=base.setup_type,
                score=round(float(sel.conviction), 2),
                win_prob=base.win_prob,
                plan=base.plan,
                thesis=sel.thesis.strip() or base.thesis,
                drivers=base.drivers,
                catalyst_tag=sel.catalyst_tag.strip() or "AI_SYNTHESIS",
                invalidation=sel.invalidation.strip() or base.invalidation,
                news_headlines=base.news_headlines,
                veto_notes="",
            )
        )

    if not ai_picks:
        return GeminiOverlayResult(
            used=False,
            status="gemini_empty_selection_fallback",
            call_cash_mode=parsed.call_cash_mode or macro.regime == "CRASH_CASH",
            market_summary=parsed.market_summary or macro.regime_reason,
            picks=[],
            vetoed=[{"symbol": k, "reason": v} for k, v in vetoed_map.items()],
        )

    return GeminiOverlayResult(
        used=True,
        status=f"ok:{settings.gemini_model}",
        call_cash_mode=parsed.call_cash_mode or macro.regime == "CRASH_CASH",
        market_summary=parsed.market_summary or macro.regime_reason,
        picks=ai_picks,
        vetoed=[{"symbol": k, "reason": v} for k, v in vetoed_map.items()],
    )
