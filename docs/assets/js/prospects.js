// Prospects (college): players' chances in the NFL draft.

import { $, $$, esc, isNum, fmt, sgn, pct, art, pctRank, heat } from "./util.js";
import { app, CFB } from "./league.js";
import { logo } from "./colors.js";
import { seg, onSeg } from "./controls.js";
import { get, TEAMS, teamLink } from "./data.js";
import { playerHref, playerLink } from "./players.js";

// ================================================================ PROSPECTS (college: the NFL draft)
const XF = { q: "", pos: "", cls: "", view: "draft", sort: "board", dir: 1, limit: 60 };
const XOPEN = new Set();
const XPOS = { QB: "Quarterbacks", RB: "Running backs", WR: "Receivers", TE: "Tight ends", DL: "Defensive line", LB: "Linebackers", DB: "Defensive backs", ST: "Specialists" };
const statLine = (p) => {
  const s = p.stats || {}, n = (k, l, d = 0) => (isNum(s[k]) ? `${fmt(s[k], d)} ${l}` : null);
  const parts = { QB: [n("pass_yds", "pass yds"), n("pass_td", "TD"), n("pass_int", "INT"), n("rush_yds", "rush yds")],
    RB: [n("rush_yds", "rush yds"), n("rush_td", "TD"), n("rec", "rec"), n("rec_yds", "rec yds")],
    WR: [n("rec", "rec"), n("rec_yds", "yds"), n("rec_td", "TD")], TE: [n("rec", "rec"), n("rec_yds", "yds"), n("rec_td", "TD")],
    DL: [n("tackles", "tkl"), n("tfl", "TFL", 1), n("sacks", "sacks", 1), n("pd", "PD")], LB: [n("tackles", "tkl"), n("tfl", "TFL", 1), n("sacks", "sacks", 1), n("ints", "INT")],
    DB: [n("tackles", "tkl"), n("pd", "PD"), n("ints", "INT")], ST: [n("tackles", "tkl")] }[p.pos] || [];
  return parts.filter(Boolean).join(" · ");
};
const XV = {
  draft: [["p10", "Top 10", "pct", "Chance of going in the top 10"], ["p32", "1st round", "pct", "Chance of going in the first round"],
    ["p100", "Top 100", "pct", "Chance of going in the top 100 (about three rounds)"], ["p300", "Drafted", "pct", "Chance of being drafted at all this spring"],
    ["espn", "Expert", "rank", "An expert big board's overall rank, where it has one (a benchmark, not a model input)"], ["comps", "Drafted comps", "comps", "Past drafted players at the same position with the closest college profile"]],
  nfl: [["p_success", "NFL regular", "pct", "Chance of a box-score line in half the team's games over the first four NFL seasons"], ["exp_g", "Exp. games", 1, "Expected NFL games with a box-score line in the first four seasons"],
    ["p300", "Drafted", "pct"], ["comps", "Drafted comps", "comps"]],
  stats: [["g", "G", 0], ["line", "Season", "line"], ["sh_main", "Main share", "share", "The player's share of the team's main job at that position: passing yards, carries, targets, sacks, tackles, or passes defensed"],
    ["best_imp", "EPA impact", 2, "Points per game above a typical backup in the player's main role (offense)"], ["team_net", "Team", 1, "Team strength: adjusted points per game, offense minus defense"]],
};
async function viewProspects() {
  if (!CFB) { app.innerHTML = `<div class="card">Prospects are on the <a href="../cfb/#/prospects">college side</a>.</div>`; return; }
  const d = await get("prospects.json", true);
  if (!d) { app.innerHTML = `<div class="card">No prospect board yet. The daily pipeline may not have run.</div>`; return; }
  const P = d.players;
  // the two top-10 boards: title, note, column labels, ten rows (13 rows each, which the CSS lines up side by side)
  const top = (key, title, note, head, show, keep = () => true, cls = "lb-row") => `<div class="card"><h2>${title}</h2><p class="note" style="margin-top:-4px">${note}</p>
        ${head}${P.filter(keep).sort((a, b) => key === "board" ? a.board - b.board : b[key] - a[key]).slice(0, 10).map((p, i) => `
        <div class="odds-row ${cls} linkrow"><span class="faint num">${i + 1}</span>
          <span class="teamcell" style="font-weight:500">${logo(TEAMS[p.team])}<span class="nm lb-nm">${playerLink(p, null, "stretch")}<span class="faint small">${esc(p.bio_pos || p.pos)} · ${esc(p.cls || "")} · ${esc(p.team || "")}</span></span></span>
          ${show(p)}</div>`).join("")}</div>`;
  const tierCells = (p) => [p.p10, p.p32, p.p100].map((v, i) => `<span class="num db-p${i === 2 ? " lead" : ""}">${pct(v)}</span>`).join("");
  const tierHead = `<div class="odds-row db-row db-head pros-head"><span></span><span></span><span>Top 10</span><span>1st rd</span><span>Top 100</span></div>`;
  const nflHead = `<div class="odds-row lb-row pros-head"><span class="span">Chance of becoming an NFL regular</span></div>`;
  app.innerHTML = `
      <div class="page-head"><div><h1>${d.draft_year} NFL Draft Prospects</h1>
        <p class="sub">Two models, built on every Division I player-season since 2008. The draft model predicts where college players get picked next spring. The NFL model predicts who becomes an NFL regular, meaning the player shows up in the box score in at least half the team's games over the first ${d.window} seasons. Both are tested on drafts they never saw. The board uses stats only, so it's ready early in the season. An expert big board set after the combine orders the top picks better (see below). Offensive linemen have no individual stats, so they aren't on the board.</p></div>${art("neural")}</div>
      <div class="grid g2 pros-pair">${top("board", "Projected draft order", "Ranked by the chance a player is drafted and how high the player would go. Columns: chance of going in each range.", tierHead, tierCells, undefined, "db-row")}
        ${top("p_success", "Best NFL bets", `Among players eligible for the ${d.draft_year} draft. A regular has a box-score line in half the team's games over the first ${d.window} NFL seasons.`, nflHead,
            (p) => `<span class="lb-bar"></span><span class="num" style="text-align:right;font-weight:600">${pct(p.p_success)}</span>`, (p) => p.eligible !== false)}</div>
      <div class="section controls">
        <input type="search" id="xq" placeholder="Search prospects or schools…" style="width:230px" value="${esc(XF.q)}" aria-label="Search prospects">
        <select id="xpos" aria-label="Position"><option value="">All positions</option>${Object.entries(XPOS).map(([k, v]) => `<option value="${k}" ${k === XF.pos ? "selected" : ""}>${v}</option>`).join("")}</select>
        <select id="xcls" aria-label="Class"><option value="">All classes</option>${["Fr", "So", "Jr", "Sr", "Gr"].map((c) => `<option ${c === XF.cls ? "selected" : ""}>${c}</option>`).join("")}</select>
        ${seg("xview", [["draft", "Draft"], ["nfl", "NFL"], ["stats", "Stats"]], XF.view)}
      </div>
      <div class="card flush tbl-wrap"><table id="xtbl" class="ratings-table"></table></div>
      <div id="xmore" style="margin-top:10px"></div>
      ${prospectMethod(d)}`;
  const redraw = () => { XF.limit = 60; drawProspects(P); };
  $("#xq").addEventListener("input", (e) => { XF.q = e.target.value; redraw(); });
  $("#xpos").addEventListener("change", (e) => { XF.pos = e.target.value; redraw(); });
  $("#xcls").addEventListener("change", (e) => { XF.cls = e.target.value; redraw(); });
  onSeg("xview", (v) => { XF.view = v; XF.sort = v === "nfl" ? "p_success" : "board"; XF.dir = v === "nfl" ? -1 : 1; redraw(); });
  drawProspects(P);
}
function drawProspects(P) {
  const cols = XV[XF.view], q = XF.q.toLowerCase();
  let rows = P.filter((p) => (!XF.pos || p.pos === XF.pos) && (!XF.cls || p.cls === XF.cls) && (!q || p.name.toLowerCase().includes(q) || String(p.team || "").toLowerCase().includes(q)));
  const k = XF.sort, dr = XF.dir;
  const v = (p) => (k === "espn" ? p.espn ?? 9999 : p[k]);
  rows.sort((a, b) => { const x = v(a), y = v(b); return typeof x === "string" || typeof y === "string" ? dr * String(x ?? "~").localeCompare(String(y ?? "~")) : dr * ((x ?? -1e9) - (y ?? -1e9)); });
  const n = rows.length, shown = rows.slice(0, XF.limit);
  const dist = {};
  cols.forEach(([c]) => (dist[c] = rows.map((p) => p[c]).filter(isNum)));
  const th = (key, label, title = "", cls = "") => `<th data-k="${key}" class="${cls} ${k === key ? "sorted" : ""}" title="${esc(title)}" scope="col">${label}${k === key ? (dr > 0 ? " ↑" : " ↓") : ""}</th>`;
  const head = `<thead><tr>${th("board", "Board", "Projected order among college players (draft model)", "rankcol")}${th("name", "Player", "", "l")}${th("team", "School", "", "l")}${cols.map(([c, l, f, t]) => ["comps", "line"].includes(f) ? `<th class="l nosort" title="${esc(t || "")}">${l}</th>` : th(c, l, t || "")).join("")}</tr></thead>`;
  const ncol = cols.length + 3;
  const body = shown.map((p) => {
    const cells = cols.map(([c, , f]) => {
      const x = p[c];
      if (f === "comps") return `<td class="l small wrap" style="min-width:200px">${(x || []).map((y) => `${esc(y.name)} <span class="faint">#${y.pick}</span>`).join(", ")}</td>`;
      if (f === "line") return `<td class="l small">${esc(statLine(p))}</td>`;
      if (f === "rank") return `<td class="num ${isNum(x) ? "" : "faint"}">${isNum(x) ? x : "–"}</td>`;
      if (f === "pct") return `<td><span class="heat num" style="background:color-mix(in srgb, var(--accent) ${Math.round(Math.min(1, x || 0) * 40)}%, transparent)">${x < 0.005 ? "<1%" : pct(x)}</span></td>`;
      if (f === "share") return `<td class="num">${isNum(x) ? pct(x) : "–"}</td>`;
      return `<td><span class="heat num" style="${heat(pctRank(dist[c], x))}">${c === "best_imp" || c === "team_net" ? sgn(x, f) : fmt(x, f)}</span></td>`;
    }).join("");
    // the name opens the player page; the rest of the row, or the arrow, opens the details below it
    const open = XOPEN.has(p.id);
    return `<tr class="xrow" data-id="${esc(p.id)}" title="Click for details. The name opens the player's stats page."><td class="rankcol">${p.board}</td>
        <td class="l">${playerLink(p)}<button type="button" class="xtog" aria-expanded="${open}" aria-label="${open ? "Hide" : "Show"} details for ${esc(p.name)}">${open ? "▾" : "▸"}</button>${p.eligible === false ? ` <span class="pill" title="Players can't be drafted until three years after high school">eligible ${p.elig_draft || "later"}</span>` : ""}<div class="small faint">${esc([p.bio_pos || p.pos, p.cls, p.ht, p.wt ? p.wt + " lbs" : null].filter(Boolean).join(" · "))}</div></td>
        <td class="l">${TEAMS[p.team] ? teamLink(p.team) : esc(p.team || "")}</td>${cells}</tr>`
      + (XOPEN.has(p.id) ? `<tr class="xdetail"><td colspan="${ncol}"><div class="xd">${prospectDetail(p)}</div></td></tr>` : "");
  }).join("");
  const tbl = $("#xtbl");
  tbl.innerHTML = head + `<tbody>${body || `<tr><td class="l faint" colspan="${ncol}">No prospects match.</td></tr>`}</tbody>`;
  sizeDetail();
  $$("tr.xrow", tbl).forEach((tr) => tr.addEventListener("click", (e) => {
    if (e.target.closest("a")) return;
    const id = tr.dataset.id, kb = !!e.target.closest(".xtog");
    if (XOPEN.has(id)) XOPEN.delete(id); else XOPEN.add(id);
    drawProspects(P);
    // the table is redrawn, so put keyboard focus back on the same arrow
    if (kb) { const b = $$("tr.xrow", tbl).find((r) => r.dataset.id === id); if (b) $(".xtog", b).focus(); }
  }));
  $$("th[data-k]", tbl).forEach((h) => h.addEventListener("click", () => {
    const key = h.dataset.k;
    if (XF.sort === key) XF.dir *= -1; else { XF.sort = key; XF.dir = ["board", "name", "team", "espn"].includes(key) ? 1 : -1; }
    drawProspects(P);
  }));
  $("#xmore").innerHTML = n > shown.length ? `<span class="small muted">Showing ${shown.length} of ${n} prospects.</span> <button class="chip" id="xm1">Show 100 more</button> <button class="chip" id="xm2">Show all</button>` : `<span class="small muted">${n} prospects.</span>`;
  if (n > shown.length) {
    $("#xm1").addEventListener("click", () => { XF.limit += 100; drawProspects(P); });
    $("#xm2").addEventListener("click", () => { XF.limit = n; drawProspects(P); });
  }
}
// the detail row spans the whole (wide) table; pin it to the visible width of the scroll box
function sizeDetail() { const t = $("#xtbl"); if (t && t.parentElement) t.style.setProperty("--xw", t.parentElement.clientWidth + "px"); }
window.addEventListener("resize", sizeDetail);
function prospectDetail(p) {
  const tiers = [["Top 10", p.p10], ["1st round", p.p32], ["Top 100", p.p100], ["Drafted", p.p300]];
  const comps = (p.comps || []).map((c) => `<tr><td class="l">${esc(c.name)} <span class="faint small">${esc(c.team)} · ${c.season}</span></td><td class="num">#${c.pick}</td><td class="num">${isNum(c.nfl_g) ? c.nfl_g : `<span class="faint">–</span>`}</td></tr>`).join("");
  return `<p class="xd-link"><a href="${playerHref(p)}">${esc(p.name)}: season-by-season stats →</a></p><div class="grid g3" style="gap:18px">
      <div><h3>Draft range</h3>${tiers.map(([l, x]) => `<div class="odds-row"><span class="small">${l}</span><div class="pbar"><span style="width:${(100 * (x || 0)).toFixed(1)}%"></span></div><span class="num">${pct(x)}</span></div>`).join("")}
        <p class="note">${isNum(p.espn) ? `The expert big board ranks this player #${p.espn} overall.` : "Not on the expert big board yet."}</p></div>
      <div><h3>This season</h3><p class="small">${esc(statLine(p)) || "–"}</p><p class="note">${p.g} games · ${isNum(p.sh_main) ? `${pct(p.sh_main)} of the team's main job at that position` : ""}${isNum(p.best_imp) ? ` · EPA impact ${sgn(p.best_imp, 2)} pts/game` : ""}</p>
        <p class="note">NFL regular: <b>${pct(p.p_success)}</b> · expected NFL games in four seasons: ${fmt(p.exp_g, 0)}</p></div>
      <div><h3>Drafted comps</h3><p class="note" style="margin:-2px 0 8px">Past drafted players at the same position with the closest final college season (size, age, team, share of the job, efficiency).</p>
        <div class="tbl-wrap"><table><thead><tr><th class="l nosort">Player</th><th class="nosort">Pick</th><th class="nosort" title="NFL games with a box-score line in the first four seasons">NFL g</th></tr></thead><tbody>${comps || `<tr><td class="l faint" colspan="3">No comps.</td></tr>`}</tbody></table></div></div></div>`;
}
function prospectMethod(d) {
  const bt = d.backtest;
  if (!bt) return "";
  const D = bt.draft, S = bt.success;
  const best = (vals, low = false) => { const v = vals.map((x) => (isNum(x) ? x : low ? 1e9 : -1e9)); return v.indexOf(low ? Math.min(...v) : Math.max(...v)); };
  const row = (lab, vals, d2, low = false) => { const b = best(vals, low); return `<tr><td class="l">${lab}</td>${vals.map((x, i) => `<td class="num ${i === b ? "best" : ""}">${isNum(x) ? fmt(x, d2) : "–"}</td>`).join("")}</tr>`; };
  const pos = Object.entries(D.by_pos || {}).map(([k, v]) => `<tr><td class="l">${esc(XPOS[k] || k)}</td><td class="num">${v.n}</td><td class="num">${fmt(v.spearman, 2)}</td><td class="num">${fmt(v.auc_drafted, 3)}</td></tr>`).join("");
  const per = (D.per_year || []).map((r) => `<tr><td class="l">${r.draft}</td><td class="num picks">${r.n_drafted}</td><td class="num">${fmt(r.auc, 3)}</td><td class="num">${fmt(r.spearman, 2)}</td><td class="num">${fmt(r.spearman_base, 2)}</td><td class="num">${isNum(r.spearman_espn) ? fmt(r.spearman_espn, 2) : "–"}</td><td class="num">${fmt(r.first_round_hits, 0)}</td></tr>`).join("");
  const ve = D.vs_espn;
  // does the model add anything to the expert final board? (prospects.blend_vs_espn: the share is chosen on earlier drafts only)
  const blendNote = (b) => b.blend > b.espn
    ? ` A blend of the two boards (about ${pct(b.share)} model, with the mix chosen on earlier drafts) orders the picks at ${fmt(b.blend, 2)}, against ${fmt(b.espn, 2)} for the expert board alone. It wins in ${b.wins} of ${b.drafts} drafts (${b.years[0]}–${b.years[1]}).`
    : ` Blending the two boards doesn't help. With the mix chosen on earlier drafts, the blend orders the ${b.years[0]}–${b.years[1]} drafts at ${fmt(b.blend, 2)}, no better than the expert board alone. By draft day, that board already reflects what the box scores show.`;
  const slots = Object.entries(d.by_slot || {}).map(([k, v]) => `<tr><td class="l">Picks ${k}</td><td class="num">${v.n}</td><td class="num">${pct(v.success)}</td><td class="num">${fmt(v.median_g, 0)}</td></tr>`).join("");
  return `<div class="section prose" style="max-width:none">
      <h2>How the prospect models work</h2>
      <div class="grid g2">
        <div class="card"><h2>Draft model</h2>
          <p class="small muted">Two gradient-boosted stages. Gradient boosting builds one model out of hundreds of small decision trees. The first stage gives each player-season the chance of being drafted that spring. The second, trained only on drafted players, predicts where the player goes. Together they give the chance of going in the top 10, the first round, or the top 100. The inputs are position, size, years since high school, class, per-game production, shares of the team's production, EPA per play, last season, career totals, team and conference strength, and the school's recent draft history. Players fewer than three years out of high school can't be drafted. Labels are real draft picks. College box scores have almost no defensive stats before 2023, so defenders' totals come from season stat tables. The board orders players by the chance of being drafted times (262 ÷ projected pick)², with long shots pulled toward an average pick. Backtest: drafts ${D.years[0]}–${D.years[1]}, each predicted from the season before by a model trained only on earlier drafts.</p>
          <div class="tbl-wrap"><table><thead><tr><th class="l nosort">Test (pooled)</th><th class="nosort">Model</th><th class="nosort">Baseline</th></tr></thead><tbody>
            ${row("Who gets drafted (AUC)", [D.model.auc_drafted, D.baseline.auc_drafted], 3)}
            ${row("Who goes in the first round (AUC)", [D.model.auc_first, D.baseline.auc_first], 3)}
            ${row("Draft order of picked players (Spearman)", [D.model.spearman_pick, D.baseline.spearman_pick], 2)}
            ${row("Board's top 32 who went in round 1 (avg)", [D.model.first_round_hits, D.baseline.first_round_hits], 1)}
            ${row("Board's top 32 who were drafted (avg)", [D.model.top32_drafted, D.baseline.top32_drafted], 1)}
          </tbody></table></div><p class="note">Baseline: the same two stages as plain logistic and linear models on position, weight, class, power-conference team, and team strength.${ve ? ` Against an expert pre-draft big board, on the ${ve.n.toLocaleString()} drafted players it ranked (${ve.years[0]}–${ve.years[1]}), draft-order Spearman is ${fmt(ve.model, 2)} for the model and ${fmt(ve.espn, 2)} for the board. Spearman measures how closely two orderings match (1 = the same order). The board is built after the combine, pro days, and interviews; the model sees only box scores, months earlier.${isNum(D.agree_espn) ? ` The two boards agree at ${fmt(D.agree_espn, 2)}.` : ""}${ve.blend ? blendNote(ve.blend) : ""}` : ""}</p></div>
        <div class="card"><h2>By position</h2><p class="note" style="margin-top:-4px">How well the board orders each position's drafted players (Spearman with the actual pick), and who gets drafted (AUC).</p>
          <div class="tbl-wrap"><table><thead><tr><th class="l nosort">Position</th><th class="nosort">Drafted</th><th class="nosort">Order</th><th class="nosort">AUC</th></tr></thead><tbody>${pos}</tbody></table></div>
          <p class="note">Production says the most about skill players. Linemen and edge rushers are drafted on size and traits as much as stats, so the model is less sure about them.</p></div>
      </div>
      <div class="section grid g2">
        <div class="card"><h2>Out of sample: the ${D.last_draft.year} draft</h2><p class="note" style="margin-top:-4px">The model's board after the ${D.last_draft.year - 1} season (trained only on earlier drafts) against where players went and their final expert pre-draft rank.</p>
          <div class="tbl-wrap"><table><thead><tr><th class="nosort">Board</th><th class="l nosort">Player</th><th class="nosort">Pos</th><th class="nosort">P(1st rd)</th><th class="nosort">Pick</th><th class="nosort">Expert final</th></tr></thead><tbody>
          ${D.last_draft.board.map((r) => `<tr><td class="num">${r.rank}</td><td class="l">${esc(r.name)} <span class="faint small">${esc(r.team || "")}</span></td><td class="faint">${esc(r.pos)}</td><td class="num">${pct(r.p32)}</td><td class="num ${r.pick == null ? "faint" : r.pick <= 32 ? "pos" : ""}">${r.pick == null ? "–" : "#" + r.pick}</td><td class="num faint">${r.espn == null ? "–" : r.espn}</td></tr>`).join("")}</tbody></table></div></div>
        <div class="card dbd-card"><h2>Draft by draft</h2><p class="note" style="margin-top:-4px">Spearman = how closely a board's order matches the actual picks among drafted players (1 = the same order). Model: box scores at the end of the college season. Expert final: an expert big board as of the draft, among the drafted players it ranked. R1 hits = the model's top 32 who went in the first round.</p>
          <div class="tbl-wrap"><table class="dbd"><thead><tr><th class="l nosort">Draft</th><th class="nosort picks">Picks</th><th class="nosort">AUC</th><th class="nosort">Model</th><th class="nosort">Baseline</th><th class="nosort">Expert final</th><th class="nosort">R1 hits</th></tr></thead><tbody>${per}</tbody></table></div></div>
      </div>
      ${S ? `<div class="section grid g2">
        <div class="card"><h2>NFL model</h2><p class="small muted">Regularized logistic and Poisson models on the same features, from a player's final college season. Regularized means the weights are pulled toward zero, so the model doesn't chase noise. An NFL regular shows up in the box score in ${S.success_g}+ regular-season games over the first ${S.window} seasons. Classes ${S.years[0]}–${S.years[1]}, each predicted by a model trained on earlier classes.</p>
          <div class="tbl-wrap"><table><thead><tr><th class="l nosort">Test</th><th class="nosort">Model</th><th class="nosort">Baseline</th><th class="nosort">Draft slot</th></tr></thead><tbody>
            ${row("All players: log loss ↓", [S.model.ll_all, S.baseline.ll_all, null], 4, true)}
            ${row("All players: NFL regular (AUC)", [S.model.auc_all, S.baseline.auc_all, null], 3)}
            ${row("Drafted players: NFL regular (AUC)", [S.model.auc_drafted, S.baseline.auc_drafted, S.draft_slot.auc_drafted], 3)}
            ${row("Drafted players: NFL games (Spearman)", [S.model.spearman_g_drafted, null, S.draft_slot.spearman_g_drafted], 2)}
          </tbody></table></div><p class="note">${S.draft_slot.auc_drafted > S.model.auc_drafted ? "Draft position still predicts NFL careers better than college numbers do. Teams see workouts, medicals, and tape." : "The model ranks drafted players' NFL careers about as well as draft position does."} The live numbers get a small calibration fix from these out-of-sample predictions.</p></div>
        <div class="card"><h2>Calibration</h2><p class="note" style="margin-top:-4px">Out-of-sample P(NFL regular) against what happened.</p>
          <div class="tbl-wrap"><table><thead><tr><th class="l nosort">Bin</th><th class="nosort">Players</th><th class="nosort">Pred.</th><th class="nosort">Obs.</th></tr></thead><tbody>
          ${(S.calibration || []).map((c) => `<tr><td class="l">${Math.round(100 * c.lo)}–${Math.round(100 * c.hi)}%</td><td class="num">${c.n.toLocaleString()}</td><td class="num">${pct(c.pred, 1)}</td><td class="num">${pct(c.obs, 1)}</td></tr>`).join("")}</tbody></table></div></div>
      </div>
      <div class="section grid g2">
        <div class="card"><h2>History by draft slot</h2><p class="note" style="margin-top:-4px">Drafted college players with four NFL seasons behind them.</p>
          <div class="tbl-wrap"><table><thead><tr><th class="l nosort">Slot</th><th class="nosort">n</th><th class="nosort">Regular</th><th class="nosort">Med. games</th></tr></thead><tbody>${slots}</tbody></table></div></div>
        <div class="card"><h2>What the NFL model likes</h2><p class="note" style="margin-top:-4px">Standardized weights in the NFL model (log-odds per SD).</p><ul class="clean plus">${d.drivers.up.slice(0, 6).map((x) => `<li>${esc(x.f)} <span class="faint num">${sgn(x.w, 2)}</span></li>`).join("")}</ul>
          <ul class="clean minus" style="margin-top:8px">${d.drivers.down.slice(0, 4).map((x) => `<li>${esc(x.f)} <span class="faint num">${sgn(x.w, 2)}</span></li>`).join("")}</ul></div>
      </div>` : ""}</div>`;
}

export { viewProspects };
