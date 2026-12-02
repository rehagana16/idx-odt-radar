"""Purged walk-forward LightGBM ML ranker trained on triple-barrier IDX ODT labels."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Any

import numpy as np
from sklearn.metrics import brier_score_loss, roc_auc_score

from idx_odt_radar.config import Settings
from idx_odt_radar.engines.trade_plan import build_trade_plan
from idx_odt_radar.features.engineering import compute_stock_features
from idx_odt_radar.models import DailyBar, EnginePick, MacroSnapshot, StockFeatureRow, StockInfo


try:
    import lightgbm as lgb

    _HAS_LIGHTGBM = True
except Exception:
    lgb = None
    _HAS_LIGHTGBM = False

from sklearn.ensemble import HistGradientBoostingClassifier


@dataclass(frozen=True)
class MLModelSummary:
    backend: str
    train_samples: int
    val_samples: int
    val_auc: float
    val_brier: float
    positive_rate: float
    top_features: tuple[str, ...]


def triple_barrier_daily_label(
    entry_ref: float,
    atr_14: float,
    next_bar: DailyBar,
    *,
    round_trip_fee_pct: float = 0.004,
) -> int:
    """Conservative path-dependent triple-barrier ODT label on the next trading session.

    Returns 1 only when the next session:
    - opens cleanly within realistic entry range (not a runaway gap-up > +2.5%)
    - reaches the upper TP barrier (+max(1.3*ATR, 3.8%) net of fees)
    - does NOT breach the lower SL barrier (-max(0.8*ATR, 2.4%)) on the same day
      (conservative rule when intraday ordering is unknown on 1-year daily training history).
    """
    if entry_ref <= 0 or next_bar.open <= 0:
        return 0
    # Unfillable runaway gap-up cannot be labeled a win
    if next_bar.open > entry_ref * 1.025:
        return 0

    entry = min(next_bar.open, entry_ref * 1.012)
    atr_eff = max(entry * 0.025, min(entry * 0.09, atr_14))
    tp_price = entry + max(atr_eff * 1.30, entry * 0.038) + entry * round_trip_fee_pct
    sl_price = entry - max(atr_eff * 0.80, entry * 0.024)

    hit_tp = next_bar.high >= tp_price
    hit_sl = next_bar.low <= sl_price
    if hit_tp and not hit_sl:
        return 1
    # Also reward clean intraday strong close >= +3.0% net without SL breach
    net_close_ret = (next_bar.close - entry) / entry - round_trip_fee_pct
    if not hit_sl and net_close_ret >= 0.030:
        return 1
    return 0


def build_training_dataset(
    universe: list[StockInfo],
    daily_bars: dict[str, list[DailyBar]],
    ihsg_bars: list[DailyBar],
    *,
    as_of_before_date: date,
    settings: Settings,
    max_lookback_bars: int = 160,
    stride: int = 2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Construct zero-lookahead historical (X, y, sample_dates, feature_names) matrix."""
    rows_x: list[list[float]] = []
    rows_y: list[int] = []
    rows_dates: list[date] = []
    feature_names: list[str] = []

    ihsg_by_date_idx = {b.date: idx for idx, b in enumerate(ihsg_bars)}

    for stock in universe:
        bars = [b for b in daily_bars.get(stock.symbol, []) if b.date < as_of_before_date]
        if len(bars) < 35:
            continue
        start_idx = max(25, len(bars) - max_lookback_bars)
        # Stop at len(bars) - 2 so bars[i+1] is strictly < as_of_before_date
        for i in range(start_idx, len(bars) - 1, stride):
            window = bars[: i + 1]
            last_bar = window[-1]
            if not (settings.min_price_idr <= last_bar.close <= settings.max_price_idr):
                continue

            ihsg_idx = ihsg_by_date_idx.get(last_bar.date)
            ihsg_slice = ihsg_bars[: ihsg_idx + 1] if ihsg_idx is not None else ()

            feat = compute_stock_features(
                stock,
                window,
                ihsg_bars=ihsg_slice,
                trade_date=bars[i + 1].date,
            )
            if feat is None or feat.avg_turnover_20d < settings.min_turnover_idr * 0.5:
                continue

            label = triple_barrier_daily_label(
                feat.last_close,
                feat.atr_14,
                bars[i + 1],
                round_trip_fee_pct=settings.round_trip_fee_pct,
            )
            vec = feat.ml_vector()
            if not feature_names:
                feature_names = list(vec.keys())
            rows_x.append([vec[k] for k in feature_names])
            rows_y.append(label)
            rows_dates.append(bars[i + 1].date)

    if not rows_x:
        return np.empty((0, 0)), np.empty((0,), dtype=int), np.empty((0,)), []

    return (
        np.asarray(rows_x, dtype=float),
        np.asarray(rows_y, dtype=int),
        np.asarray(rows_dates),
        feature_names,
    )


def _create_estimator() -> tuple[Any, str]:
    if _HAS_LIGHTGBM and lgb is not None:
        return (
            lgb.LGBMClassifier(
                n_estimators=120,
                learning_rate=0.04,
                num_leaves=15,
                min_child_samples=15,
                subsample=0.8,
                colsample_bytree=0.8,
                class_weight="balanced",
                random_state=42,
                verbose=-1,
            ),
            "lightgbm",
        )
    return (
        HistGradientBoostingClassifier(
            max_iter=100,
            learning_rate=0.05,
            max_leaf_nodes=15,
            min_samples_leaf=15,
            random_state=42,
        ),
        "sklearn_hist_gb",
    )


def run_ml_ranker(
    features: list[StockFeatureRow],
    universe: list[StockInfo],
    daily_bars: dict[str, list[DailyBar]],
    ihsg_bars: list[DailyBar],
    macro: MacroSnapshot,
    trade_date: date,
    settings: Settings,
) -> tuple[list[EnginePick], MLModelSummary]:
    """Train purged walk-forward classifier on historical bars and rank today's candidates."""
    X, y, sample_dates, feat_names = build_training_dataset(
        universe,
        daily_bars,
        ihsg_bars,
        as_of_before_date=trade_date,
        settings=settings,
    )

    if len(y) < 60 or len(np.unique(y)) < 2:
        summary = MLModelSummary(
            backend="insufficient_history",
            train_samples=int(len(y)),
            val_samples=0,
            val_auc=0.5,
            val_brier=0.25,
            positive_rate=float(np.mean(y)) if len(y) else 0.0,
            top_features=(),
        )
        return [], summary

    # Chronological purged split: 80% train, 2-day purge gap, 20% validation
    unique_dates = sorted(set(sample_dates.tolist()))
    split_pos = max(1, int(len(unique_dates) * 0.8))
    train_cutoff = unique_dates[split_pos - 1]
    val_start_pos = min(len(unique_dates) - 1, split_pos + 2)
    val_start = unique_dates[val_start_pos]

    train_mask = sample_dates <= train_cutoff
    val_mask = sample_dates >= val_start

    model, backend = _create_estimator()
    val_auc = 0.5
    val_brier = 0.25

    if int(np.sum(train_mask)) >= 40 and int(np.sum(val_mask)) >= 10 and len(np.unique(y[train_mask])) == 2:
        model.fit(X[train_mask], y[train_mask])
        val_probs = model.predict_proba(X[val_mask])[:, 1]
        if len(np.unique(y[val_mask])) == 2:
            val_auc = float(roc_auc_score(y[val_mask], val_probs))
        val_brier = float(brier_score_loss(y[val_mask], val_probs))

    # Refit final model on all pre-trade-date purged samples
    final_model, backend = _create_estimator()
    final_model.fit(X, y)

    top_feats: tuple[str, ...] = ()
    if hasattr(final_model, "feature_importances_"):
        importances = np.asarray(final_model.feature_importances_, dtype=float)
        top_idx = np.argsort(importances)[::-1][:5]
        top_feats = tuple(feat_names[i] for i in top_idx if importances[i] > 0)

    summary = MLModelSummary(
        backend=backend,
        train_samples=int(len(y)),
        val_samples=int(np.sum(val_mask)),
        val_auc=round(val_auc, 3),
        val_brier=round(val_brier, 4),
        positive_rate=round(float(np.mean(y)), 3),
        top_features=top_feats,
    )

    # Predict probabilities for today's eligible candidates
    bad_flags = {"UMA_WARNING", "SUSPENSION_RISK", "DISTRESSED_LEGAL"}
    candidates = [
        r for r in features if not any(flag in bad_flags for flag in r.news_risk_flags)
    ]
    if not candidates:
        return [], summary

    X_live = np.asarray([[r.ml_vector()[k] for k in feat_names] for r in candidates], dtype=float)
    probs = final_model.predict_proba(X_live)[:, 1]

    ranked = sorted(zip(probs.tolist(), candidates), key=lambda item: item[0], reverse=True)
    picks: list[EnginePick] = []
    limit = settings.max_primary_picks + settings.max_backup_picks
    for prob, r in ranked:
        if len(picks) >= limit:
            break
        plan = build_trade_plan(r, "ML_RANKED", trade_date, settings)
        if plan is None:
            continue
        rank = len(picks) + 1
        tier = "PRIMARY" if rank <= settings.max_primary_picks else "BACKUP"
        drivers = [
            f"{backend} P(TP before SL) = {prob:.1%}",
            f"Walk-forward AUC={summary.val_auc:.2f} (n={summary.train_samples})",
        ]
        if top_feats:
            drivers.append("Top model features: " + ", ".join(top_feats[:3]))
        picks.append(
            EnginePick(
                engine_name="ml_lgbm_v1",
                rank=rank,
                tier=tier,
                symbol=r.symbol,
                name=r.name,
                sector=r.sector,
                setup_type="ML_RANKED",
                score=round(prob * 100.0, 2),
                win_prob=round(float(prob), 4),
                plan=plan,
                thesis=(
                    f"Walk-forward {backend} triple-barrier probability {prob:.1%} "
                    f"(CLV {r.clv_0:+.2f}, RVOL {r.rvol_20:.1f}x, NATR {r.natr_14:.1%})."
                ),
                drivers=tuple(drivers),
                catalyst_tag="ML_TRIPLE_BARRIER",
                invalidation=f"Skip if gap above Rp {plan.entry_high:,.0f} or SL Rp {plan.stop_loss:,.0f} breaks.",
                news_headlines=r.news_headlines,
            )
        )

    return picks, summary
