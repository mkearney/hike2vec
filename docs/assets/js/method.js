// Method: one card per model, and the backtests.

import { esc, fmt, sgn, pct, art, scrollAfterDraw } from "./util.js";
import { app, CFB } from "./league.js";
import { get } from "./data.js";

// ================================================================ METHOD
// One compact card per model (docs/<league>/data/models.json, built by hike2vec/model_cards.py at every deploy).
const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
const day = (iso) => { if (!iso) return ""; const [y, m, d] = String(iso).slice(0, 10).split("-").map(Number); return `${MONTHS[m - 1]} ${d}, ${y}`; };
let VERSIONING = "", TESTING = "";   // hover text, from models.json
const PERF_KIND = { oos: "Out-of-sample results", partial: "Partial test", insample: "In-sample only", none: "No out-of-sample test" };

function modelCard(m) {
  const p = m.perf || {}, ev = m.eval, tr = m.trained || {};
  const row = (k, v) => (v ? `<dt>${k}</dt><dd>${v}</dd>` : "");
  const tested = ev ? `<b>${esc([ev.period, ev.n].filter(Boolean).join(" · "))}</b><br>${esc(ev.method)}${ev.run ? `, run ${day(ev.run)}` : ""}`
    : `<span class="faint">Not separately evaluated.</span>`;
  const st = m.stale ? `<p class="mc-stale">Run before ${m.stale.name ? `${esc(m.stale.name)} ` : ""}v${esc(m.stale.v)} (${day(m.stale.date)}).</p>` : "";
  return `<article class="card mc" id="model-${esc(m.id)}">
      <header class="mc-head"><h3>${esc(m.name)}</h3><span class="mc-ver" title="${esc(`Released ${day(m.released)}. ${VERSIONING}`)}">v${esc(m.version)}</span></header>
      <p class="mc-purpose">${esc(m.purpose)}</p>
      <div class="mc-perf ${esc(p.kind || "none")}">
        <div class="mc-kind" title="${esc(TESTING)}">${PERF_KIND[p.kind] || PERF_KIND.none}</div>
        ${(p.tiles || []).length ? `<div class="mc-tiles">${p.tiles.map((t) => `<div title="${esc(t.h || "")}"><b>${esc(t.v)}</b><span>${esc(t.k)}</span></div>`).join("")}</div>` : ""}
        ${p.text ? `<p class="mc-note">${esc(p.text)}</p>` : ""}${(p.notes || []).map((n) => `<p class="mc-note">${esc(n)}</p>`).join("")}${st}
      </div>
      <dl class="mc-dl">${row("Tested", tested)}${row("Approach", esc(m.approach))}${row("Data", esc(m.data))}${row("Features", esc(m.features))}${row("Limits", esc(m.limits))}</dl>
      <footer class="mc-foot">
        <span>${tr.date ? `${esc(tr.label || "Last trained")}: <b>${day(tr.date)}</b>${tr.cadence ? ` · ${esc(tr.cadence)}` : ""}` : esc((tr.cadence || "").replace(/^./, (x) => x.toUpperCase()))}</span>
        <details class="mc-log"><summary>Version history (${(m.changelog || []).length})</summary>
          <ol>${(m.changelog || []).map((c) => `<li><b>v${esc(c.v)}</b> <span class="faint">${day(c.date)}</span> ${esc(c.note)}</li>`).join("")}</ol></details>
      </footer>
    </article>`;
}

function backtestTables(bt) {
  if (!bt || !bt.subsets) return "";
  const lab = Object.fromEntries((bt.models || []).map((m) => [m.key, m.label]));
  const table = (sub, title, note) => {
    const S = bt.subsets[sub];
    if (!S) return "";
    const keys = (bt.models || []).map((m) => m.key).filter((k) => S[k]);
    const best = Math.min(...keys.filter((k) => k !== "line").map((k) => S[k].log_loss));
    return `<h3 class="mc-bt-h">${title}</h3><div class="tbl-wrap"><table><thead><tr><th class="l nosort">Model</th><th class="nosort">Games</th><th class="nosort">Log loss ↓</th><th class="nosort">Brier ↓</th><th class="nosort">Picked ↑</th><th class="nosort">RMSE ↓</th><th class="nosort hide-sm" title="Log loss minus the linear model's, with a 95% bootstrap interval">vs linear</th></tr></thead><tbody>
        ${keys.map((k) => { const m = S[k], v = m.vs_ref; return `<tr><td class="l">${k === "line" ? `<i>${esc(lab[k])}</i>` : esc(lab[k])}${k === bt.final ? ` <span class="pill acc">live</span>` : ""}</td><td>${m.n.toLocaleString()}</td><td class="${m.log_loss === best ? "best" : ""}">${fmt(m.log_loss, 4)}</td><td>${fmt(m.brier, 4)}</td><td>${pct(m.accuracy, 1)}</td><td>${fmt(m.rmse, 2)}</td><td class="hide-sm faint small">${v ? `${sgn(v.delta, 4)} (${sgn(v.lo, 4)} to ${sgn(v.hi, 4)})` : ""}</td></tr>`; }).join("")}</tbody></table></div>${note ? `<p class="note">${note}</p>` : ""}`;
  };
  const cols = ["elo", "points", "kalman", "linear", "net", "blend"];
  const seasons = (bt.by_season || []).map((r) => `<tr><td class="l">${r.season}</td><td>${r.n}</td>${cols.map((k) => `<td>${fmt(r[k], 4)}</td>`).join("")}<td class="faint">${fmt(r.w_net, 1)}</td></tr>`).join("");
  return `<details class="card mc-bt"><summary>Full backtest tables: every rating and model, seasons ${bt.seasons[0]}–${bt.seasons[1]}</summary>
      <p class="note">Season-ahead: each season predicted by models trained only on earlier seasons, from features as of the week before. The closing line is a benchmark, never an input.</p>
      ${table("all", "All games")}${table("playoffs", CFB ? "Bowl and playoff games" : "Playoff games", "Few games, so the differences here are mostly noise.")}
      ${table("lines", "Games with a closing line", "Older lines are a consensus; newer ones come from a single sportsbook.")}
      ${seasons ? `<h3 class="mc-bt-h">By season (log loss)</h3><div class="tbl-wrap"><table><thead><tr><th class="l nosort">Season</th><th class="nosort">Games</th><th class="nosort">Elo</th><th class="nosort">Adj. pts</th><th class="nosort">Kalman</th><th class="nosort">Linear</th><th class="nosort">Net</th><th class="nosort">Blend</th><th class="nosort">Net weight</th></tr></thead><tbody>${seasons}</tbody></table></div>` : ""}
    </details>`;
}

async function viewMethod(_, params) {
  if (params && params.get("card")) scrollAfterDraw(`model-${params.get("card")}`);
  const [mc, bt] = await Promise.all([get("models.json", true), get("backtest.json", true)]);
  VERSIONING = (mc && mc.versioning) || ""; TESTING = (mc && mc.testing) || "";
  const groups = mc && mc.models ? mc.groups.map((g, i) => `<section class="mc-group"><h2>${esc(g)}</h2>
        <div class="mc-grid">${mc.models.filter((m) => m.group === g).map(modelCard).join("")}</div>${i === 0 ? backtestTables(bt) : ""}</section>`).join("")
    : `<div class="card"><p class="muted">The model cards for this league haven't been published yet.</p></div>`;
  app.innerHTML = `<div class="page-head"><div><h1>Method</h1></div>${art("vector")}</div>
      ${groups}`;
}

export { viewMethod };
