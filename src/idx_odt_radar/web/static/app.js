const IS_STATIC = Boolean(window.__ODT_STATIC__);
const LOCAL_FILLS_KEY = "odt_real_fills_v1";

const state = {
  health: null,
  runs: [],
  currentRun: null,
  selectedEngine: null,
  arenaRecentByPickId: {},
  capitalIdr: Number(localStorage.getItem("odt_capital_idr")) || 1500000,
};

function readLocalFills() {
  try {
    return JSON.parse(localStorage.getItem(LOCAL_FILLS_KEY) || "[]");
  } catch {
    return [];
  }
}

function saveLocalFill(entry) {
  const list = readLocalFills();
  const shares = entry.actual_lots * 100;
  const grossBuy = entry.actual_entry * shares;
  const grossSell = entry.actual_exit * shares;
  const fee = Math.round((grossBuy * 0.0015 + grossSell * 0.0025) * 100) / 100;
  const netPnl = Math.round(((grossSell - grossBuy) - fee) * 100) / 100;
  const netRet = grossBuy > 0 ? Math.round((netPnl / grossBuy) * 100000) / 1000 : 0;
  const record = {
    fill_id: Date.now(),
    pick_id: entry.pick_id,
    trade_date: entry.trade_date,
    symbol: entry.symbol.toUpperCase(),
    actual_entry: entry.actual_entry,
    actual_exit: entry.actual_exit,
    actual_lots: entry.actual_lots,
    actual_fee_idr: fee,
    actual_net_pnl_idr: netPnl,
    actual_net_return_pct: netRet,
    notes: entry.notes || "",
    logged_at_wib: new Date().toISOString(),
  };
  list.unshift(record);
  localStorage.setItem(LOCAL_FILLS_KEY, JSON.stringify(list));
  return record;
}

const PALETTE = ["#38bdf8", "#22c55e", "#f59e0b", "#a78bfa", "#f43f5e", "#2dd4bf", "#fb923c"];

function fmtIdr(val) {
  if (val === null || val === undefined || Number.isNaN(Number(val))) return "-";
  return "Rp " + Math.round(Number(val)).toLocaleString("id-ID");
}

function fmtPct(val) {
  if (val === null || val === undefined || Number.isNaN(Number(val))) return "-";
  const n = Number(val);
  return (n >= 0 ? "+" : "") + n.toFixed(2) + "%";
}

function showToast(msg) {
  const el = document.getElementById("toast");
  el.textContent = msg;
  el.classList.remove("hidden");
  clearTimeout(el._timer);
  el._timer = setTimeout(() => el.classList.add("hidden"), 4000);
}

async function apiJson(url, opts = {}) {
  const res = await fetch(url, {
    headers: { "Content-Type": "application/json" },
    ...opts,
  });
  const data = await res.json();
  if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
  return data;
}

function calcClientLotSizing(capitalIdr, entryHigh, stopLoss) {
  const lotSize = 100;
  const buyFee = 0.0015;
  const sellFee = 0.0025;
  const perSlot = capitalIdr / 3;
  const costPerLot = entryHigh * lotSize * (1 + buyFee);
  if (costPerLot <= 0 || costPerLot > perSlot) {
    return { lots: 0, cost: costPerLot, maxLoss: 0, affordable: false };
  }
  const byBudget = Math.floor(perSlot / costPerLot);
  const riskPerLot = (Math.max(0, entryHigh - stopLoss) + entryHigh * (buyFee + sellFee)) * lotSize;
  const byRisk = riskPerLot > 0 ? Math.max(1, Math.floor((capitalIdr * 0.04) / riskPerLot)) : byBudget;
  const lots = Math.max(1, Math.min(byBudget, byRisk));
  const gross = lots * lotSize * entryHigh;
  const fee = gross * (buyFee + sellFee);
  const maxLoss = Math.max(0, (entryHigh - stopLoss) * lots * lotSize) + fee;
  return { lots, cost: gross * (1 + buyFee), maxLoss, affordable: true };
}

function updateClock() {
  const now = new Date();
  const str = new Intl.DateTimeFormat("en-GB", {
    timeZone: "Asia/Jakarta",
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
    hour12: false,
  }).format(now);
  document.getElementById("wibClock").textContent = `${str} WIB`;
}

async function loadHealth() {
  const data = await apiJson(IS_STATIC ? "./api/health.json" : "/api/health");
  state.health = data;
  const badge = document.getElementById("geminiBadge");
  badge.textContent = data.gemini_configured ? `AI: ${data.gemini_model}` : "AI: Quant+ML Mode";
  badge.className = "pill " + (data.gemini_configured ? "pill-blue" : "pill-muted");

  const sched = data.scheduler;
  const jobsHtml = (sched.jobs || [])
    .map((j) => `<div><strong>${j.id}</strong> -> ${j.next_run_wib || "paused"}</div>`)
    .join("");
  const modeLine = IS_STATIC
    ? `<div><strong>Hosting:</strong> Static GitHub Pages (exported ${(data.exported_at_wib || "").slice(0, 16)} WIB)</div>`
    : `<div><strong>Scheduler:</strong> ${sched.running ? "ACTIVE (Asia/Jakarta)" : "DISABLED"}</div>`;
  document.getElementById("schedulerInfo").innerHTML = `
    ${modeLine}
    <div><strong>Price Cap:</strong> ${fmtIdr(data.price_range_idr[0])} - ${fmtIdr(data.price_range_idr[1])}</div>
    <div><strong>Min Turnover:</strong> ${fmtIdr(data.min_turnover_idr)} / day</div>
    <div><strong>Friction:</strong> ${data.round_trip_fee_pct}% RT fee + ${data.slippage_ticks} tick slippage</div>
    ${jobsHtml}
  `;

  if (IS_STATIC) {
    document.querySelectorAll("#tab-lab .btn-grid button, #emptySampleBtn, #emptyLiveBtn").forEach((b) => {
      b.disabled = true;
      b.title = "Runs automatically via GitHub Actions (trigger manually in your repo Actions tab).";
    });
  }
}

async function loadRuns(selectRunId = null) {
  const { runs } = await apiJson(IS_STATIC ? "./api/runs.json" : "/api/runs");
  state.runs = runs;
  const sel = document.getElementById("runSelector");
  sel.innerHTML = "";
  if (!runs.length) {
    const opt = document.createElement("option");
    opt.textContent = "No sealed runs";
    sel.appendChild(opt);
    renderBrief(null);
    return;
  }
  runs.forEach((r) => {
    const opt = document.createElement("option");
    opt.value = r.run_id;
    opt.textContent = `${r.trade_date} [${r.evidence_tier}] #${r.run_id}`;
    sel.appendChild(opt);
  });
  const targetId = selectRunId || runs[0].run_id;
  sel.value = targetId;
  await loadBrief(targetId);
}

async function loadBrief(runId = null) {
  let url;
  if (IS_STATIC) {
    url = runId ? `./api/runs/${runId}.json` : "./api/brief_latest.json";
  } else {
    url = runId ? `/api/brief/latest?run_id=${runId}` : "/api/brief/latest";
  }
  const { run } = await apiJson(url);
  state.currentRun = run;
  state.selectedEngine = run ? run.active_engine : null;
  renderBrief(run);
}

function tierBadgeClass(tier) {
  if (tier === "LIVE_VALID") return "pill-green";
  if (tier === "LATE_AFTER_OPEN") return "pill-amber";
  return "pill-blue";
}

function regimeBadgeClass(regime) {
  if (regime === "RISK_ON") return "pill-green";
  if (regime === "CRASH_CASH") return "pill-red";
  if (regime === "CAUTIOUS") return "pill-amber";
  return "pill-muted";
}

function gradeBadge(status) {
  if (!status) return `<span class="pill pill-muted">PENDING EOD</span>`;
  if (status.startsWith("WIN")) return `<span class="pill pill-green">${status}</span>`;
  if (status.startsWith("LOSS")) return `<span class="pill pill-red">${status}</span>`;
  return `<span class="pill pill-amber">${status}</span>`;
}

function renderBrief(run) {
  const empty = document.getElementById("briefEmpty");
  const content = document.getElementById("briefContent");
  if (!run) {
    empty.classList.remove("hidden");
    content.classList.add("hidden");
    return;
  }
  empty.classList.add("hidden");
  content.classList.remove("hidden");

  const tierEl = document.getElementById("evidenceTierBadge");
  tierEl.textContent = run.evidence_tier;
  tierEl.className = "pill " + tierBadgeClass(run.evidence_tier);

  const regEl = document.getElementById("regimeBadge");
  regEl.textContent = run.macro_regime;
  regEl.className = "pill " + regimeBadgeClass(run.macro_regime);

  document.getElementById("sealMeta").textContent =
    `Date ${run.trade_date} | Sealed ${run.created_at_wib.slice(11, 16)} WIB | SHA ${run.payload_sha256.slice(0, 10)}`;

  const cashEl = document.getElementById("cashModeBanner");
  if (run.cash_mode) {
    cashEl.classList.remove("hidden");
    document.getElementById("cashModeReason").textContent =
      `No live trades recommended today (${run.market_summary}). Shadow Top-3 sealed below for scoreboard verification.`;
  } else {
    cashEl.classList.add("hidden");
  }

  // Macro strip
  const m = run.macro || {};
  const tiles = [
    ["EIDO (IDX ETF)", m.eido_ret_pct],
    ["S&P 500", m.sp500_ret_pct],
    ["Nasdaq", m.nasdaq_ret_pct],
    ["VIX Chg", m.vix_chg_pct, true],
    ["USD/IDR", m.usdidr_chg_pct, true],
    ["Gold", m.gold_ret_pct],
    ["Brent Oil", m.oil_ret_pct],
    ["Coal Proxy", m.coal_ret_pct],
  ];
  document.getElementById("macroStrip").innerHTML = tiles
    .map(([label, val, invert]) => {
      const cls = val == null ? "muted" : (invert ? (val > 0 ? "neg" : "pos") : (val >= 0 ? "pos" : "neg"));
      return `<div class="macro-tile"><div class="k">${label}</div><div class="v ${cls}">${fmtPct(val)}</div></div>`;
    })
    .join("");

  document.getElementById("marketSummaryText").textContent = run.market_summary || "-";

  const dh = run.data_health || {};
  const ml = run.ml_summary || {};
  document.getElementById("dataHealthChips").innerHTML = `
    <span class="pill pill-muted">Eligible: ${dh.eligible_stocks ?? "-"} / ${dh.scanned_universe ?? "-"}</span>
    <span class="pill pill-muted">FCA Blocked: ${(dh.excluded?.fca_board || 0) + (dh.excluded?.fca_intraday || 0)}</span>
    <span class="pill pill-muted">ML AUC: ${ml.val_auc ?? "-"} (${ml.backend || "n/a"})</span>
    <span class="pill pill-muted">News: ${dh.news_items_fetched ?? 0}</span>
  `;

  // Engine switcher pills
  const engines = Object.keys(run.picks_by_engine || {});
  const pillsWrap = document.getElementById("enginePills");
  pillsWrap.innerHTML = engines
    .map((eng) => {
      const isAct = eng === state.selectedEngine;
      const tag = eng === run.active_engine ? " ★" : "";
      const count = (run.picks_by_engine[eng] || []).length;
      return `<button class="eng-btn ${isAct ? "active" : ""}" data-engine="${eng}">${eng}${tag} (${count})</button>`;
    })
    .join("");

  pillsWrap.querySelectorAll(".eng-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.selectedEngine = btn.dataset.engine;
      renderBrief(run);
    });
  });

  renderPickCards(run);

  // Vetoed tickers
  const vetoBox = document.getElementById("vetoedSection");
  if (run.vetoed && run.vetoed.length) {
    vetoBox.classList.remove("hidden");
    document.getElementById("vetoedList").innerHTML = run.vetoed
      .map((v) => `<li><strong>${v.symbol}</strong>: ${v.reason}</li>`)
      .join("");
  } else {
    vetoBox.classList.add("hidden");
  }
}

function renderPickCards(run) {
  const picks = (run.picks_by_engine || {})[state.selectedEngine] || [];
  const grid = document.getElementById("picksGrid");
  if (!picks.length) {
    grid.innerHTML = `<div class="empty-card"><p class="muted">No qualifying setups emitted by <strong>${state.selectedEngine}</strong> under current liquidity, Rp 5,000 cap, and net R:R rules.</p></div>`;
    return;
  }

  grid.innerHTML = picks
    .map((p) => {
      const rat = p.rationale || {};
      const sizing = calcClientLotSizing(state.capitalIdr, p.entry_high, p.stop_loss);
      const cardCls = p.tier === "PRIMARY" ? "primary" : (p.tier === "SHADOW_CASH" ? "shadow" : "");
      const tierPill = p.tier === "PRIMARY" ? "pill-blue" : (p.tier === "SHADOW_CASH" ? "pill-amber" : "pill-muted");
      const gradeHtml = p.grade_status
        ? `${gradeBadge(p.grade_status)} <span class="mono ${p.net_pnl_idr >= 0 ? "pos" : "neg"}">${fmtPct(p.net_return_pct)}</span>`
        : gradeBadge(null);

      const driversHtml = (rat.drivers || []).map((d) => `<li>${d}</li>`).join("");
      const newsHtml = (rat.news_headlines || []).length
        ? `<div class="muted" style="font-size:11px;">News: ${rat.news_headlines[0]}</div>`
        : "";

      return `
        <article class="pick-card ${cardCls}">
          <div class="pick-head">
            <div>
              <div class="ticker">#${p.rank} ${p.symbol}</div>
              <div class="company">${rat.name || p.symbol} · ${rat.sector || "IDX"}</div>
            </div>
            <div class="badges">
              <span class="pill ${tierPill}">${p.tier}</span>
              <span class="pill pill-muted">Score ${p.score}</span>
            </div>
          </div>

          <div class="levels-grid">
            <div class="lvl"><div class="k">Entry Zone (09:00-10:30)</div><div class="v">${p.entry_low} - ${p.entry_high}</div></div>
            <div class="lvl"><div class="k">Stop Loss (SL)</div><div class="v neg">${p.stop_loss}</div></div>
            <div class="lvl"><div class="k">TP1 / TP2</div><div class="v pos">${p.tp1} / ${p.tp2}</div></div>
            <div class="lvl"><div class="k">Net R:R (after 0.40%)</div><div class="v">${rat.net_rr_tp1}x · Exit 15:50</div></div>
          </div>

          <div class="sizing-strip">
            <div><span class="muted">Lots (100sh)</span><strong>${sizing.affordable ? sizing.lots + " lot" : "Over Cap"}</strong></div>
            <div><span class="muted">Est. Cost</span><strong>${fmtIdr(sizing.cost)}</strong></div>
            <div><span class="muted">Max SL Risk</span><strong class="neg">${fmtIdr(sizing.maxLoss)}</strong></div>
          </div>

          <p class="thesis">${rat.thesis || ""}</p>
          <ul class="driver-list">${driversHtml}</ul>
          ${newsHtml}

          <div class="card-foot">
            <div>${gradeHtml}</div>
            <button class="btn btn-secondary btn-sm log-fill-btn"
              data-pick-id="${p.pick_id}"
              data-date="${run.trade_date}"
              data-symbol="${p.symbol}"
              data-entry="${p.entry_high}"
              data-exit="${p.tp1}"
              data-lots="${sizing.lots || p.lots}">
              Log My Fill
            </button>
          </div>
        </article>
      `;
    })
    .join("");

  grid.querySelectorAll(".log-fill-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      openFillModal({
        pick_id: btn.dataset.pickId,
        date: btn.dataset.date,
        symbol: btn.dataset.symbol,
        entry: btn.dataset.entry,
        exit: btn.dataset.exit,
        lots: btn.dataset.lots,
      });
    });
  });
}

function renderEquitySvg(containerId, equityCurves) {
  const el = document.getElementById(containerId);
  const seriesKeys = Object.keys(equityCurves || {}).filter((k) => (equityCurves[k] || []).length > 0);
  if (!seriesKeys.length) {
    el.innerHTML = `<p class="muted">No graded equity points yet.</p>`;
    return;
  }

  const allDates = [...new Set(seriesKeys.flatMap((k) => equityCurves[k].map((pt) => pt.date)))].sort();
  const allVals = seriesKeys.flatMap((k) => equityCurves[k].map((pt) => pt.equity_idr));
  const minV = Math.min(...allVals) * 0.99;
  const maxV = Math.max(...allVals) * 1.01;
  const spanV = Math.max(1, maxV - minV);
  const w = 780;
  const h = 190;
  const padL = 68;
  const padR = 16;
  const padT = 14;
  const padB = 26;

  const xFor = (idx) =>
    allDates.length === 1
      ? padL + (w - padL - padR) / 2
      : padL + (idx / (allDates.length - 1)) * (w - padL - padR);
  const yFor = (val) => padT + (1 - (val - minV) / spanV) * (h - padT - padB);

  const lines = seriesKeys
    .map((key, sIdx) => {
      const color = PALETTE[sIdx % PALETTE.length];
      const mapByDate = Object.fromEntries(equityCurves[key].map((pt) => [pt.date, pt.equity_idr]));
      const pts = [];
      let lastVal = null;
      allDates.forEach((d, idx) => {
        if (mapByDate[d] !== undefined) lastVal = mapByDate[d];
        if (lastVal !== null) pts.push(`${xFor(idx).toFixed(1)},${yFor(lastVal).toFixed(1)}`);
      });
      if (pts.length === 1) {
        const [cx, cy] = pts[0].split(",");
        return `<circle cx="${cx}" cy="${cy}" r="4.5" fill="${color}" />`;
      }
      return `<polyline fill="none" stroke="${color}" stroke-width="2.2" points="${pts.join(" ")}" />`;
    })
    .join("");

  const legend = seriesKeys
    .map((key, sIdx) => `<span><i class="legend-dot" style="background:${PALETTE[sIdx % PALETTE.length]}"></i>${key}</span>`)
    .join("");

  el.innerHTML = `
    <svg viewBox="0 0 ${w} ${h}" style="width:100%;height:auto;display:block;">
      <line x1="${padL}" y1="${padT}" x2="${padL}" y2="${h - padB}" stroke="#253244" />
      <line x1="${padL}" y1="${h - padB}" x2="${w - padR}" y2="${h - padB}" stroke="#253244" />
      <text x="4" y="${padT + 10}" fill="#8b9bb0" font-size="10" font-family="monospace">${fmtIdr(maxV)}</text>
      <text x="4" y="${h - padB}" fill="#8b9bb0" font-size="10" font-family="monospace">${fmtIdr(minV)}</text>
      <text x="${padL}" y="${h - 6}" fill="#8b9bb0" font-size="10" font-family="monospace">${allDates[0]}</text>
      <text x="${w - padR - 66}" y="${h - 6}" fill="#8b9bb0" font-size="10" font-family="monospace">${allDates[allDates.length - 1]}</text>
      ${lines}
    </svg>
    <div class="chart-legend">${legend}</div>
  `;
}

async function loadArena() {
  const incLate = document.getElementById("chkIncludeLate").checked;
  const incSample = document.getElementById("chkIncludeSample").checked;
  let url;
  if (IS_STATIC) {
    if (incLate && incSample) url = "./api/arena_all.json";
    else if (incLate) url = "./api/arena_live_late.json";
    else if (incSample) url = "./api/arena_live_sample.json";
    else url = "./api/arena_live.json";
  } else {
    url = `/api/arena?include_late=${incLate}&include_sample=${incSample}`;
  }
  const data = await apiJson(url);
  (data.recent_trades || []).forEach((t) => {
    state.arenaRecentByPickId[String(t.pick_id)] = t;
  });
  renderEquitySvg("arenaChart", data.equity_curves);

  const tbody = document.getElementById("arenaTableBody");
  if (!data.leaderboard.length) {
    tbody.innerHTML = `<tr><td colspan="9" class="muted">No graded picks match selected evidence filters yet.</td></tr>`;
  } else {
    tbody.innerHTML = data.leaderboard
      .map(
        (r) => `
        <tr>
          <td><strong>${r.engine}</strong></td>
          <td>${r.filled_picks} / ${r.total_picks}</td>
          <td>${r.fill_rate_pct}%</td>
          <td class="${r.win_rate_pct >= 50 ? "pos" : "neg"}">${r.win_rate_pct}%</td>
          <td class="${r.avg_net_return_pct >= 0 ? "pos" : "neg"}">${fmtPct(r.avg_net_return_pct)}</td>
          <td>${r.profit_factor}</td>
          <td class="${r.cumulative_pnl_idr >= 0 ? "pos" : "neg"}">${fmtIdr(r.cumulative_pnl_idr)}</td>
          <td class="neg">-${r.max_drawdown_pct}%</td>
          <td>${r.avg_alpha_vs_ihsg_pct != null ? fmtPct(r.avg_alpha_vs_ihsg_pct) : "-"}</td>
        </tr>`
      )
      .join("");
  }

  const tradesBody = document.getElementById("recentTradesBody");
  if (!data.recent_trades.length) {
    tradesBody.innerHTML = `<tr><td colspan="10" class="muted">No graded trades yet.</td></tr>`;
  } else {
    tradesBody.innerHTML = data.recent_trades
      .map(
        (t) => `
        <tr>
          <td>${t.trade_date}</td>
          <td>${t.engine_name}</td>
          <td><strong>${t.symbol}</strong></td>
          <td>${t.tier}</td>
          <td>${gradeBadge(t.status)}${t.same_bar_conflict ? ' <span class="pill pill-red">SL_TIE</span>' : ""}</td>
          <td>${t.fill_price ?? "-"}</td>
          <td>${t.exit_price ?? "-"}</td>
          <td class="${t.net_return_pct >= 0 ? "pos" : "neg"}">${fmtPct(t.net_return_pct)}</td>
          <td class="${t.net_pnl_idr >= 0 ? "pos" : "neg"}">${fmtIdr(t.net_pnl_idr)}</td>
          <td>${t.data_source}</td>
        </tr>`
      )
      .join("");
  }
}

async function loadJournal() {
  let fills = [];
  let summary = { count: 0, wins: 0, win_rate_pct: 0, cumulative_pnl_idr: 0, avg_real_vs_paper_gap_pct: null };
  if (IS_STATIC) {
    const serverData = await apiJson("./api/fills.json").catch(() => ({ fills: [] }));
    const localFills = readLocalFills().map((f) => {
      const matched = f.pick_id ? state.arenaRecentByPickId[String(f.pick_id)] : null;
      return {
        ...f,
        paper_net_return_pct: matched ? matched.net_return_pct : null,
        paper_net_pnl_idr: matched ? matched.net_pnl_idr : null,
      };
    });
    fills = [...localFills, ...(serverData.fills || [])];
    const totalPnl = fills.reduce((acc, x) => acc + Number(x.actual_net_pnl_idr || 0), 0);
    const wins = fills.filter((x) => Number(x.actual_net_pnl_idr || 0) > 0).length;
    const paired = fills.filter((x) => x.paper_net_return_pct != null);
    const avgGap = paired.length
      ? Math.round((paired.reduce((a, x) => a + (x.actual_net_return_pct - x.paper_net_return_pct), 0) / paired.length) * 100) / 100
      : null;
    summary = {
      count: fills.length,
      wins,
      win_rate_pct: fills.length ? Math.round((wins / fills.length) * 1000) / 10 : 0,
      cumulative_pnl_idr: Math.round(totalPnl * 100) / 100,
      avg_real_vs_paper_gap_pct: avgGap,
    };
  } else {
    const res = await apiJson("/api/fills");
    fills = res.fills;
    summary = res.summary;
  }
  document.getElementById("journalKpis").innerHTML = `
    <div class="kpi-card"><div class="k">Logged Real Trades</div><div class="v">${summary.count}</div></div>
    <div class="kpi-card"><div class="k">Real Win Rate</div><div class="v">${summary.win_rate_pct}%</div></div>
    <div class="kpi-card"><div class="k">Real Net PnL</div><div class="v ${summary.cumulative_pnl_idr >= 0 ? "pos" : "neg"}">${fmtIdr(summary.cumulative_pnl_idr)}</div></div>
    <div class="kpi-card"><div class="k">Real vs Paper Gap</div><div class="v">${summary.avg_real_vs_paper_gap_pct != null ? fmtPct(summary.avg_real_vs_paper_gap_pct) : "-"}</div></div>
  `;

  const body = document.getElementById("journalTableBody");
  if (!fills.length) {
    body.innerHTML = `<tr><td colspan="10" class="muted">No actual broker fills logged yet. Click "Log My Fill" on any Morning Brief card.</td></tr>`;
    return;
  }
  body.innerHTML = fills
    .map((f) => {
      const gap = f.paper_net_return_pct != null ? f.actual_net_return_pct - f.paper_net_return_pct : null;
      return `
        <tr>
          <td>${f.trade_date}</td>
          <td><strong>${f.symbol}</strong></td>
          <td>${f.actual_lots}</td>
          <td>${f.actual_entry}</td>
          <td>${f.actual_exit}</td>
          <td class="${f.actual_net_return_pct >= 0 ? "pos" : "neg"}">${fmtPct(f.actual_net_return_pct)}</td>
          <td class="${f.actual_net_pnl_idr >= 0 ? "pos" : "neg"}">${fmtIdr(f.actual_net_pnl_idr)}</td>
          <td>${f.paper_net_return_pct != null ? fmtPct(f.paper_net_return_pct) : "-"}</td>
          <td>${gap != null ? fmtPct(gap) : "-"}</td>
          <td>${f.notes || ""}</td>
        </tr>`;
    })
    .join("");
}

async function loadBacktest() {
  const { backtest } = await apiJson(IS_STATIC ? "./api/backtest_latest.json" : "/api/backtest/latest");
  const tbody = document.getElementById("backtestTableBody");
  if (!backtest) {
    document.getElementById("backtestMeta").textContent = "No walk-forward backtest run recorded yet.";
    tbody.innerHTML = `<tr><td colspan="9" class="muted">Run a sample or live walk-forward backtest above.</td></tr>`;
    return;
  }
  const s = backtest.summary;
  document.getElementById("backtestMeta").textContent =
    `Mode: ${backtest.mode} | ${backtest.start_date} -> ${backtest.end_date} (${s.sessions_tested} sessions, base ${fmtIdr(s.starting_capital_idr)})`;
  renderEquitySvg("backtestChart", s.equity_curves);
  tbody.innerHTML = (s.engines || [])
    .map(
      (r) => `
      <tr>
        <td><strong>${r.engine}</strong></td>
        <td>${r.filled_picks}/${r.total_picks}</td>
        <td>${r.fill_rate_pct}%</td>
        <td class="${r.win_rate_pct >= 50 ? "pos" : "neg"}">${r.win_rate_pct}%</td>
        <td class="${r.avg_net_return_pct >= 0 ? "pos" : "neg"}">${fmtPct(r.avg_net_return_pct)}</td>
        <td>${r.profit_factor}</td>
        <td class="${r.cumulative_pnl_idr >= 0 ? "pos" : "neg"}">${fmtIdr(r.cumulative_pnl_idr)}</td>
        <td class="neg">-${r.max_drawdown_pct}%</td>
        <td>${r.intraday_5m_pct}%</td>
      </tr>`
    )
    .join("");
}

function openFillModal(preset = {}) {
  document.getElementById("fillPickId").value = preset.pick_id || "";
  document.getElementById("fillDate").value = preset.date || new Date().toISOString().slice(0, 10);
  document.getElementById("fillSymbol").value = preset.symbol || "";
  document.getElementById("fillEntry").value = preset.entry || "";
  document.getElementById("fillExit").value = preset.exit || "";
  document.getElementById("fillLots").value = preset.lots || 1;
  document.getElementById("fillNotes").value = "";
  document.getElementById("fillModal").classList.remove("hidden");
}

function closeFillModal() {
  document.getElementById("fillModal").classList.add("hidden");
}

async function runAction(btn, url, body, label) {
  const prev = btn.textContent;
  btn.disabled = true;
  btn.textContent = `Running ${label}...`;
  try {
    await apiJson(url, { method: "POST", body: JSON.stringify(body) });
    showToast(`${label} completed.`);
    await Promise.all([loadHealth(), loadRuns(), loadArena(), loadBacktest()]);
  } catch (err) {
    showToast(`Error: ${err.message}`);
  } finally {
    btn.disabled = false;
    btn.textContent = prev;
  }
}

function wireEvents() {
  document.querySelectorAll(".tab").forEach((tab) => {
    tab.addEventListener("click", () => {
      document.querySelectorAll(".tab").forEach((t) => t.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      tab.classList.add("active");
      document.getElementById("tab-" + tab.dataset.tab).classList.add("active");
      if (tab.dataset.tab === "arena") loadArena();
      if (tab.dataset.tab === "journal") loadJournal();
      if (tab.dataset.tab === "lab") loadBacktest();
    });
  });

  document.getElementById("runSelector").addEventListener("change", (e) => {
    if (e.target.value) loadBrief(Number(e.target.value));
  });

  const capInput = document.getElementById("capitalInput");
  capInput.value = state.capitalIdr;
  capInput.addEventListener("input", (e) => {
    const v = Number(e.target.value);
    if (v >= 500000) {
      state.capitalIdr = v;
      localStorage.setItem("odt_capital_idr", String(v));
      if (state.currentRun) renderPickCards(state.currentRun);
    }
  });

  document.getElementById("chkIncludeLate").addEventListener("change", loadArena);
  document.getElementById("chkIncludeSample").addEventListener("change", loadArena);

  document.getElementById("emptySampleBtn").addEventListener("click", (e) =>
    runAction(e.target, "/api/actions/morning", { sample: true }, "Sample Scan")
  );
  document.getElementById("emptyLiveBtn").addEventListener("click", (e) =>
    runAction(e.target, "/api/actions/morning", { sample: false }, "Live Scan")
  );
  document.getElementById("btnRunLiveMorning").addEventListener("click", (e) =>
    runAction(e.target, "/api/actions/morning", { sample: false }, "Live Morning Scan")
  );
  document.getElementById("btnRunLiveGrade").addEventListener("click", (e) =>
    runAction(e.target, "/api/actions/grade", { sample: false }, "Live EOD 5m Grade")
  );
  document.getElementById("btnRunSampleMorning").addEventListener("click", (e) =>
    runAction(e.target, "/api/actions/morning", { sample: true }, "Sample Scan")
  );
  document.getElementById("btnRunSampleGrade").addEventListener("click", (e) =>
    runAction(e.target, "/api/actions/grade", { sample: true }, "Sample 5m Grade")
  );
  document.getElementById("btnRunSampleBacktest").addEventListener("click", (e) =>
    runAction(e.target, "/api/actions/backtest", { sample: true, days: 30, mode: "intraday_5m" }, "Sample Backtest")
  );
  document.getElementById("btnRunLiveBacktest").addEventListener("click", (e) =>
    runAction(e.target, "/api/actions/backtest", { sample: false, days: 30, mode: "intraday_5m" }, "Live Backtest")
  );

  document.getElementById("openManualFillBtn").addEventListener("click", () => openFillModal());
  document.getElementById("closeFillModal").addEventListener("click", closeFillModal);
  document.getElementById("cancelFillBtn").addEventListener("click", closeFillModal);

  document.getElementById("fillForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    const pickIdRaw = document.getElementById("fillPickId").value;
    const entryObj = {
      pick_id: pickIdRaw ? Number(pickIdRaw) : null,
      trade_date: document.getElementById("fillDate").value,
      symbol: document.getElementById("fillSymbol").value.toUpperCase(),
      actual_entry: Number(document.getElementById("fillEntry").value),
      actual_exit: Number(document.getElementById("fillExit").value),
      actual_lots: Number(document.getElementById("fillLots").value),
      notes: document.getElementById("fillNotes").value,
    };
    try {
      if (IS_STATIC) {
        saveLocalFill(entryObj);
        closeFillModal();
        showToast("Actual fill saved to browser localStorage.");
      } else {
        await apiJson("/api/fills", { method: "POST", body: JSON.stringify(entryObj) });
        closeFillModal();
        showToast("Actual broker fill saved.");
      }
      await loadJournal();
    } catch (err) {
      showToast(`Error: ${err.message}`);
    }
  });
}

async function boot() {
  wireEvents();
  updateClock();
  setInterval(updateClock, 1000);
  await Promise.all([loadHealth(), loadRuns(), loadArena(), loadJournal(), loadBacktest()]);
}

boot().catch((err) => showToast("Boot error: " + err.message));
