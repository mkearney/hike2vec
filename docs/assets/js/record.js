// Track record: locked forecasts against the betting line.

import { $, esc, isNum, fmt, etTime, sgn, pct, art, dateFmt, timeFmt } from "./util.js";
import { app, cache, LEAGUE } from "./league.js";
import { logo } from "./colors.js";
import { showTip, hideTip } from "./tooltip.js";
import { TEAMS } from "./data.js";

// ================================================================ TRACK RECORD
// Our forecasts against the betting line, as they were locked before each game. The record is kept in hoop2vec's
// `bets` branch (hoop2vec/bets.py saves one pick per game 48 hours before kickoff and never edits it), and track.json
// there summarizes it for both sites. The page reads the freshest copy and falls back to the one deployed with the
// site (pages.yml). Nothing here is recomputed from today's models.
const TRACK = ["https://raw.githubusercontent.com/mkearney/hoop2vec/bets/track.json", "../data/track.json"];
const LEDGER_URL = "https://github.com/mkearney/hoop2vec/commits/bets/";
const REC = { all: false };
async function track() {
  if ("track" in cache) return cache.track;
  for (const u of TRACK) {
    try { const r = await fetch(u, { cache: "no-cache" }); if (r.ok) return (cache.track = await r.json()); } catch (e) { /* try the next copy */ }
  }
  return (cache.track = null);
}
// record helpers. Spreads are the home team's (−3 means the home team is favored by 3); "model" is our home margin.
const num1 = (v) => (Number.isInteger(v) ? String(v) : Number(v).toFixed(1));
const wl = (x) => (x && x.w + x.l + (x.push || 0) ? `${x.w}-${x.l}${x.push ? "-" + x.push : ""}` : "0-0");
function recTeam(r, side) {
  const id = r[side + "_id"], ab = r[side];
  const t = Object.values(TEAMS).find((x) => (id && String(x.id) === String(id)) || (!id && x.abbr === ab));
  return { t, name: t ? t.team : ab, short: t ? t.abbr || ab : ab };
}
const recSpread = (name, v) => `${esc(name)} ${v === 0 ? "pick" : (v < 0 ? "−" : "+") + num1(Math.abs(v))}`;
function recLine(r, h, a) {   // the favorite and its number
  if (!isNum(r.line)) return "–";
  return r.line <= 0 ? recSpread(h.short, r.line) : recSpread(a.short, -r.line);
}
const recOurs = (r, h, a) => (!isNum(r.model) ? "–" : Math.abs(r.model) < 0.05 ? "Even" : `${esc(r.model > 0 ? h.short : a.short)} by ${fmt(Math.abs(r.model))}`);
const recSide = (r, h, a) => (r.side === "home" ? recSpread(h.short, r.line) : recSpread(a.short, -r.line));
const recGame = (h, a) => `<span class="rec-game">${logo(a.t)}<span>${esc(a.short)}</span><span class="faint">at</span>${logo(h.t)}<span>${esc(h.short)}</span></span>`;
const recPill = (res) => `<span class="pill ${res === "win" ? "good" : res === "loss" ? "bad" : ""}">${res === "win" ? "Won" : res === "loss" ? "Lost" : res === "push" ? "Push" : "–"}</span>`;

function recChart(el, series) {
  const pts = (series || []).filter((p) => isNum(p[1]) && isNum(p[2]));
  if (pts.length < 2) { el.innerHTML = `<p class="faint small">The chart starts after two game days.</p>`; return; }
  const W = Math.max(300, Math.min(1000, el.clientWidth || 640)), H = W < 500 ? 190 : 230, P = { l: 30, r: 46, t: 14, b: 24 };   // drawn at the card's width, so labels keep their size
  const ys = pts.flatMap((p) => [p[1], p[2]]);
  let lo = Math.min(...ys), hi = Math.max(...ys);
  const pad = Math.max(0.5, (hi - lo) * 0.15); lo = Math.max(0, lo - pad); hi += pad;
  const n = pts.length - 1;
  const x = (i) => P.l + (i / n) * (W - P.l - P.r);
  const y = (v) => P.t + (1 - (v - lo) / (hi - lo)) * (H - P.t - P.b);
  const step = [0.5, 1, 2, 5, 10].find((s) => (hi - lo) / s <= 5) || 20;
  let grid = "";
  for (let v = Math.ceil(lo / step) * step; v <= hi; v += step) grid += `<line class="grid-line" x1="${P.l}" x2="${W - P.r}" y1="${y(v)}" y2="${y(v)}"/><text x="${P.l - 6}" y="${y(v) + 3}" text-anchor="end">${num1(v)}</text>`;
  const day = (s) => new Date(s + "T12:00:00Z").toLocaleDateString("en-US", { month: "short", day: "numeric" });
  const path = (k) => pts.map((p, i) => `${i ? "L" : "M"}${x(i).toFixed(1)},${y(p[k]).toFixed(1)}`).join("");
  const ticks = [0, Math.floor(n / 2), n].filter((v, i, a) => a.indexOf(v) === i)
    .map((i) => `<text x="${x(i)}" y="${H - 6}" text-anchor="${i === 0 ? "start" : i === n ? "end" : "middle"}">${day(pts[i][0])}</text>`).join("");
  const last = pts[n], gap = Math.abs(y(last[1]) - y(last[2])) < 13 ? 7 : 0, up = y(last[1]) <= y(last[2]);
  const end = (k, label, cls, dy) => `<circle cx="${x(n)}" cy="${y(last[k])}" r="3.5" class="${cls}"/><text class="rec-end" x="${x(n) + 8}" y="${y(last[k]) + 4 + dy}">${label}</text>`;
  el.innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Average miss on the final margin, in points, for our forecast (${fmt(last[1])}) and the line (${fmt(last[2])}).">
      ${grid}<path d="${path(2)}" class="rec-line-mkt"/><path d="${path(1)}" class="rec-line-us"/>
      <line class="hover-line" id="hl" y1="${P.t}" y2="${H - P.b}" style="display:none"/>
      ${end(2, "Line", "rec-dot-mkt", up ? gap : -gap)}${end(1, "Us", "rec-dot-us", up ? -gap : gap)}${ticks}
      <rect x="${P.l}" y="0" width="${W - P.l - P.r}" height="${H}" fill="transparent" id="hz"/></svg>`;
  const svg = $("svg", el), hz = $("#hz", el), hl = $("#hl", el);
  const move = (e) => {
    const b = svg.getBoundingClientRect();
    const i = Math.max(0, Math.min(n, Math.round(((((e.clientX - b.left) / b.width) * W - P.l) / (W - P.l - P.r)) * n)));
    hl.setAttribute("x1", x(i)); hl.setAttribute("x2", x(i)); hl.style.display = "";
    showTip(`<b>${day(pts[i][0])}</b><br>Us: ${fmt(pts[i][1])} points<br>Line: ${fmt(pts[i][2])} points<br>${pts[i][3]} games so far`, e);
  };
  hz.addEventListener("pointermove", move);
  hz.addEventListener("pointerdown", move);
  hz.addEventListener("pointerleave", () => { hl.style.display = "none"; hideTip(); });
}

async function viewRecord() {
  REC.all = false;
  const d = await track();
  const L = d && d.leagues ? d.leagues[LEAGUE] : null;
  const head = `<div class="page-head"><div><h1>Track record</h1><p class="sub">Our forecast for every game is locked two days before kickoff, then graded against the betting line. Later model changes never touch it.</p></div>${art("arc")}</div>`;
  if (!L) {
    app.innerHTML = head + `<div class="card">${d ? "The first locked forecasts show up here two days before the next kickoff." : "The record couldn't be loaded. Try again in a minute."}</div>`;
    return;
  }
  const s = L.summary || {}, open = L.open || [], done = L.graded || [];
  const tile = (k, v, r) => `<div class="tile"><span class="k">${k}</span><span class="v num">${v}</span><span class="r">${r}</span></div>`;
  const tiles = s.n ? [
    tile("Closer to the final margin", pct(s.closer), `us ${s.closer_n}, line ${s.line_closer_n}${s.tie_n ? `, ${s.tie_n} even` : ""}`),
    tile("Average miss", `${fmt(s.miss_model)} <span class="rec-vs">vs</span> ${fmt(s.miss_line)}`, "points, us vs the line"),
    tile("Against the spread", wl(s.ats), s.ats && isNum(s.ats.win) ? `${pct(s.ats.win, 1)}; 52.4% breaks even` : "our side of the line"),
    s.total ? tile("Over/under", wl(s.total), isNum(s.total.win) ? `${pct(s.total.win, 1)} on totals` : "our side of the total") : "",
    s.clv_n ? tile("Line moved our way", pct(s.clv_beat), `${sgn(s.clv)} points on average, ${s.clv_n} games`) : "",
  ].join("") : "";
  const rowOpen = (r) => {
    const h = recTeam(r, "home"), a = recTeam(r, "away");
    return `<tr><td class="l faint">${dateFmt(r.start)}, ${timeFmt(r.start)}</td><td class="l">${recGame(h, a)}</td><td>${recOurs(r, h, a)}</td><td>${recLine(r, h, a)}</td><td><b>${recSide(r, h, a)}</b></td></tr>`;
  };
  const rowDone = (r) => {
    const h = recTeam(r, "home"), a = recTeam(r, "away");
    const won = r.home_score > r.away_score ? h.short : r.away_score > r.home_score ? a.short : null;
    const fin = isNum(r.home_score) ? `${esc(won || a.short)} ${Math.max(r.home_score, r.away_score)}-${Math.min(r.home_score, r.away_score)}` : "";
    const closer = r.closer === "model" ? `<span class="pos">Us</span>` : r.closer === "line" ? "Line" : r.closer === "tie" ? "Even" : "";
    return `<tr><td class="l faint">${dateFmt(r.start)}</td><td class="l">${recGame(h, a)}</td><td>${recOurs(r, h, a)}</td><td>${recLine(r, h, a)}</td><td>${fin}</td><td>${closer}</td><td>${recSide(r, h, a)} ${recPill(r.result)}</td></tr>`;
  };
  const SHOW = 25;
  const draw = () => {
    const list = REC.all ? done : done.slice(0, SHOW);
    app.innerHTML = head + `
      ${tiles ? `<div class="tiles">${tiles}</div>` : ""}
      ${s.n ? `<div class="card section"><div class="section-head"><h2 style="margin:0">Average miss</h2><span class="small faint">Points off the final margin, all games so far</span></div><div class="chart" id="rec-chart"></div></div>` : ""}
      <div class="section"><div class="section-head"><h2 style="margin:0">Locked, not played yet</h2></div>
        ${open.length ? `<div class="card flush"><div class="tbl-wrap"><table class="rec"><thead><tr><th class="l nosort">Kickoff</th><th class="l nosort">Game</th>
          <th class="nosort" title="Our forecast of the final margin when it was locked">Our forecast</th><th class="nosort" title="The point spread when our forecast was locked">Line</th><th class="nosort" title="The side of the line our forecast favors">Our side</th></tr></thead>
          <tbody>${open.map(rowOpen).join("")}</tbody></table></div></div>` : `<div class="card faint">Nothing locked right now. Forecasts lock two days before kickoff.</div>`}</div>
      <div class="section"><div class="section-head"><h2 style="margin:0">Graded</h2>${done.length ? `<span class="small faint">Newest first</span>` : ""}</div>
        ${done.length ? `<div class="card flush"><div class="tbl-wrap"><table class="rec"><thead><tr><th class="l nosort">Date</th><th class="l nosort">Game</th>
          <th class="nosort" title="Our forecast of the final margin when it was locked">Our forecast</th><th class="nosort" title="The point spread when our forecast was locked">Line</th><th class="nosort">Final</th>
          <th class="nosort" title="Whose number was closer to the final margin: our forecast or the line">Closer</th><th class="nosort" title="Our side of the line, and how it did">Our side</th></tr></thead>
          <tbody>${list.map(rowDone).join("")}</tbody></table></div>${!REC.all && done.length > SHOW ? `<button class="rec-more" id="rec-more">Show all ${done.length}</button>` : ""}</div>`
        : `<div class="card faint">No games graded yet.</div>`}</div>
      <p class="note">${L.since ? `Started ${dateFmt(L.since)}. ` : ""}${d.updated ? `Updated ${etTime(String(d.updated).replace("T", " ").slice(0, 16))}. ` : ""}Every change to the record has a public time stamp in <a href="${LEDGER_URL}">its history</a>.</p>`;
    if (s.n) recChart($("#rec-chart"), L.series);
    const more = $("#rec-more"); if (more) more.addEventListener("click", () => { const y = window.scrollY; REC.all = true; draw(); window.scrollTo(0, y); });
  };
  draw();
}

export { viewRecord };
