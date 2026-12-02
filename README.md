# IDX ODT Radar (`idx-odt-radar`)

Experimental high-risk Indonesian Stock Exchange (IDX) one-day-trade (ODT / BPJS: *Beli Pagi Jual Sore*) morning recommendation engine, multi-engine accuracy arena, and strict 5-minute intraday EOD verification ledger.

## What It Does

1. **08:00 WIB Morning Scan**: Fetches free market, macro (`EIDO`, `^GSPC`, `^IXIC`, `^VIX`, `IDR=X`, Gold, Oil, Copper, Coal proxies), IDX stock list, and Indonesian market RSS news (CNBC Indonesia, Kontan).
2. **Micro-Budget & Safety Filtering**: Keeps liquid high-beta IDX stocks with 20-day average turnover >= Rp 5B and price Rp 50 to Rp 5,000 (affordable for a Rp 1M-2M micro-budget), while excluding FCA (*Papan Pemantauan Khusus*) via board metadata, local override list, and a 5-minute periodic call-auction signature detector.
3. **Six-Engine Accuracy Arena**:
   - `quant_breakout_v1` - CLV accumulation, late-session 5m surge, and RVOL breakout
   - `quant_squeeze_v1` - NR7 / inside-day / Bollinger-Keltner volatility squeeze
   - `quant_reversion_v1` - Oversold RSI(2) flush + lower-wick rejection bounce
   - `quant_macro_v1` - Overnight EIDO/commodity sector tailwind + optional EOD broker flow
   - `ml_lgbm_v1` - Purged walk-forward LightGBM trained on triple-barrier ODT labels
   - `ensemble_v1` - Rank-weighted Quant + ML consensus
   - `gemini_ai_v1` - Optional Gemini API catalyst & trap veto synthesis (gracefully degrades to `ensemble_v1` if `GEMINI_API_KEY` is unset)
4. **Honest Pre-08:45 WIB Seal & 16:30 WIB 5m Replay Grading**:
   - Every run is SHA-256 sealed in SQLite (`data/odt_ledger.db`). Only runs sealed before `08:45 WIB` earn `LIVE_VALID` status.
   - EOD grading replays actual 5-minute intraday bars chronologically (`09:00-10:30 WIB` entry window, `MISSED_GAP_UP` never counted as a fake win, worst-case SL-first tie-breaker on same-bar conflicts, `15:50 WIB` forced time-stop, `0.40%` round-trip IDX fee + `1-tick` slippage).
   - On `CRASH_CASH` macro days, the primary brief calls `CASH / 0-TRADE` while sealing shadow Top-3 picks to empirically measure whether sitting out saved money.

## Quick Start

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -e ".[dev]"
Copy-Item .env.example .env

# Run full offline tests
.venv\Scripts\python.exe -m pytest -v

# Offline sample workflow (never pollutes live evidence)
.venv\Scripts\python.exe -m idx_odt_radar.cli morning --sample
.venv\Scripts\python.exe -m idx_odt_radar.cli grade --sample
.venv\Scripts\python.exe -m idx_odt_radar.cli backtest --sample
.venv\Scripts\python.exe -m idx_odt_radar.cli arena

# Start web dashboard + WIB scheduler on http://localhost:8030
.venv\Scripts\python.exe -m idx_odt_radar.cli serve --port 8030
```

## Docker Compose

```powershell
docker compose up --build
```

Dashboard runs on `http://localhost:8030` with `./data` and `./.cache` persisted on disk.

## Optional EOD Broker Summary Drop-In

Drop daily broker summary CSV files into `data/broker_summary/{SYMBOL}-{YYYY-MM-DD}.csv` with columns such as `broker,buy_val,sell_val,net_val,type` (Indonesian/English aliases supported) to enable bandarmologi accumulation bonuses in `quant_macro_v1`.
