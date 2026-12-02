"""Optional EOD Broker Summary (Bandarmologi) CSV reader for accumulation scoring."""

from __future__ import annotations

import csv
from datetime import date
from pathlib import Path
from typing import Optional

from idx_odt_radar.models import BrokerFlowSummary

_BROKER_KEYS = ("broker", "kode_broker", "broker_code", "code")
_BUY_KEYS = ("buy_val", "buy_value", "beli", "nilai_beli", "b_val")
_SELL_KEYS = ("sell_val", "sell_value", "jual", "nilai_jual", "s_val")
_NET_KEYS = ("net_val", "net_value", "net", "selisih")
_TYPE_KEYS = ("type", "investor_type", "kategori", "origin")


def _pick_col(row: dict[str, str], aliases: tuple[str, ...]) -> Optional[str]:
    lower_map = {k.strip().lower(): v for k, v in row.items() if k}
    for alias in aliases:
        if alias in lower_map and str(lower_map[alias]).strip() != "":
            return str(lower_map[alias]).strip()
    return None


def _to_float(raw: Optional[str]) -> float:
    if raw is None:
        return 0.0
    cleaned = raw.replace(",", "").replace("_", "").strip()
    try:
        return float(cleaned)
    except ValueError:
        return 0.0


def parse_broker_summary_csv(path: Path, symbol: str, trade_date: date) -> Optional[BrokerFlowSummary]:
    if not path.exists():
        return None

    buyers: list[float] = []
    sellers: list[float] = []
    net_foreign = 0.0
    total_buy = 0.0
    total_sell = 0.0

    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            broker = _pick_col(row, _BROKER_KEYS)
            if not broker:
                continue
            buy_val = _to_float(_pick_col(row, _BUY_KEYS))
            sell_val = _to_float(_pick_col(row, _SELL_KEYS))
            net_raw = _pick_col(row, _NET_KEYS)
            net_val = _to_float(net_raw) if net_raw is not None else (buy_val - sell_val)

            if buy_val == 0.0 and sell_val == 0.0 and net_val != 0.0:
                if net_val > 0:
                    buy_val = net_val
                else:
                    sell_val = abs(net_val)

            total_buy += max(0.0, buy_val)
            total_sell += max(0.0, sell_val)
            if net_val > 0:
                buyers.append(net_val)
            elif net_val < 0:
                sellers.append(abs(net_val))

            inv_type = (_pick_col(row, _TYPE_KEYS) or "").lower()
            if "foreign" in inv_type or "asing" in inv_type or inv_type == "f":
                net_foreign += net_val

    total_val = max(total_buy, total_sell)
    if total_val <= 0:
        return None

    buyers.sort(reverse=True)
    sellers.sort(reverse=True)
    top3_buy = sum(buyers[:3]) / total_val
    top3_sell = sum(sellers[:3]) / total_val
    net_ratio = top3_buy - top3_sell

    if net_ratio >= 0.18:
        label = "BIG_ACC"
    elif net_ratio >= 0.06:
        label = "SMALL_ACC"
    elif net_ratio <= -0.18:
        label = "BIG_DIST"
    elif net_ratio <= -0.06:
        label = "SMALL_DIST"
    else:
        label = "NEUTRAL"

    return BrokerFlowSummary(
        symbol=symbol.upper(),
        trade_date=trade_date,
        top3_buy_concentration=round(top3_buy, 4),
        top3_sell_concentration=round(top3_sell, 4),
        net_top3_ratio=round(net_ratio, 4),
        net_foreign_idr=round(net_foreign, 2),
        total_value_idr=round(total_val, 2),
        label=label,
    )


def load_latest_broker_flows(
    broker_dir: Path,
    symbols: list[str],
    as_of_date: date,
) -> dict[str, BrokerFlowSummary]:
    """Load optional broker summary CSVs matching {SYMBOL}-{YYYY-MM-DD}.csv."""
    if not broker_dir.exists():
        return {}
    results: dict[str, BrokerFlowSummary] = {}
    date_tag = as_of_date.isoformat()
    for sym in symbols:
        candidate = broker_dir / f"{sym.upper()}-{date_tag}.csv"
        if candidate.exists():
            parsed = parse_broker_summary_csv(candidate, sym, as_of_date)
            if parsed is not None:
                results[sym.upper()] = parsed
    return results
