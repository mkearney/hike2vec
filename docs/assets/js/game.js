// A game's own page: score, situation, win probability chart, biggest swings, box score, and every drive.

import { $, $$, esc, isNum, fmt, sgn, pct, ord, slugify, art, dateFmt, timeFmt, clamp, onLeave } from "./util.js";
import { app, CFB, LG } from "./league.js";
import { logo, tcPair } from "./colors.js";
import { showTip, hideTip } from "./tooltip.js";
import { get, wxText, LAB_ICON, labHref } from "./data.js";
import { FEED, LIVE, liveModel, toCap, cleanText, readGame, liveStats } from "./live.js";

// ---------------------------------------------------------------- page pieces
const dpct = (d) => (!isNum(d) ? "" : Math.abs(d) < 0.005 ? "0%" : `${d > 0 ? "+" : "−"}${Math.round(Math.abs(d) * 100)}%`);
const qName = (q) => (q >= 5 ? (q === 5 ? "OT" : `${q - 4}OT`) : ord(q));
const playDD = (p) => (p.valid ? `${ord(p.s.down)} & ${p.s.togo >= p.s.yl ? "Goal" : p.s.togo}` : "");
const sideCls = (G, id) => (id === G.home.id ? "h" : "a");
function statusLine(G) {
  const st = G.status, t = st.type || {};
  if (G.state === "pre") return `Kickoff ${dateFmt(G.date)}, ${timeFmt(G.date)}`;
  if (G.state === "post") return t.detail && /OT/.test(t.detail) ? "Final, overtime" : "Final";
  if (/HALFTIME/.test(t.name || "")) return "Halftime";
  if (/END_PERIOD/.test(t.name || "")) return `End of the ${ord(G.q)}`;
  return `${G.q >= 5 ? qName(G.q) : `${ord(G.q)} quarter`} · ${esc(st.displayClock || "")}`;
}
const FOOTBALL = `<svg class="poss" viewBox="0 0 20 12" aria-hidden="true"><ellipse cx="10" cy="6" rx="9" ry="5.2"/><path d="M6.5 6h7M8.2 4.6v2.8M10 4.6v2.8M11.8 4.6v2.8"/></svg>`;
function heroSide(G, t) {
  const to = G.state === "in" && isNum(t.used) && !(CFB && G.q >= 5) ? clamp(toCap(G.q) - t.used, 0, 3) : null;
  const name = t.site ? `<a href="#/team/${slugify(t.site.team)}">${esc(t.nick)}</a>` : esc(t.nick);
  const ball = G.state === "in" && t.poss ? `<span class="sr">has the ball</span>${FOOTBALL}` : "";
  const won = G.final && ((t.side === "home" && G.final.hs > G.final.as) || (t.side === "away" && G.final.as > G.final.hs));
  return `<div class="lg-side ${t.side}${G.final && !won ? " lost" : ""}">
      ${logo(t, "lg")}<div class="lg-name"><span class="nm">${name}${ball}</span>
        <span class="small faint">${esc(t.record || "")}${to !== null ? ` <span class="tos" title="${to} timeout${to === 1 ? "" : "s"} left" aria-label="${to} timeouts left">${[0, 1, 2].map((k) => `<i class="${k < to ? "on" : ""}"></i>`).join("")}</span>` : ""}</span></div>
      <b class="lg-score num" data-side="${t.side}">${G.state === "pre" ? "" : t.score}</b></div>`;
}
// after the game: who won, what the forecast said, and the winner's lowest point along the way
function finalLine(G, pre) {
  const { hs, as } = G.final;
  if (hs === as) return `<div class="lg-wp"><p class="small muted lg-wp-note">Tie game.${isNum(pre) ? ` Before kickoff: ${esc(pre >= 0.5 ? G.home.nick : G.away.nick)} ${pct(Math.max(pre, 1 - pre))}.` : ""}</p></div>`;
  const w = hs > as ? G.home : G.away, of = (p) => (w === G.home ? p : 1 - p);
  const low = G.points.filter((p) => !p.end).reduce((m, p) => (!m || of(p.wp) < of(m.wp) ? p : m), null);
  const bits = [`${esc(w.nick)} win.`];
  if (isNum(pre)) bits.push(`Before kickoff, the model gave them ${pct(of(pre))}.`);
  if (low && of(low.wp) < 0.5) bits.push(`Their lowest point was ${pct(of(low.wp))}${low.play ? `, ${qName(low.play.q)} ${esc(low.play.clk || "")}` : ""}.`);
  return `<div class="lg-wp"><p class="small muted lg-wp-note">${bits.join(" ")}</p></div>`;
}
function heroHTML(G) {
  const last = G.plays[G.plays.length - 1];
  const dd = G.state === "in" && last && last.e && last.e.down >= 1 && last.e.down <= 4 && last.e.yl >= 1
    ? `${ord(last.e.down)} & ${last.e.togo >= last.e.yl ? "Goal" : last.e.togo} at ${spotText(G, last.e)}` : "";
  const red = dd && last.e.yl <= 20;
  const pre = G.pg ? G.pg.p_home : null;
  const wpH = isNum(G.wp) ? G.wp : G.state === "pre" ? pre : null;
  const since = isNum(pre) && isNum(G.wp) && G.state !== "pre" && !G.final ? G.wp - pre : null;
  const wpLine = G.final ? finalLine(G, pre) : isNum(wpH) ? `<div class="lg-wp">
        <div class="lg-wp-nums"><span class="a"><b class="num">${pct(1 - wpH)}</b> ${esc(G.away.abbr)}</span><span class="lg-wp-k">${G.final ? "Final" : G.state === "pre" ? "Pregame win probability" : "Win probability"}</span><span class="h">${esc(G.home.abbr)} <b class="num">${pct(wpH)}</b></span></div>
        <div class="prob lg-bar" role="img" aria-label="${esc(`${G.away.nick} ${pct(1 - wpH)}, ${G.home.nick} ${pct(wpH)}`)}"><i style="width:${(1 - wpH) * 100}%"></i><i style="width:${wpH * 100}%"></i></div>
        ${G.state === "pre" || G.final ? "" : `<p class="small faint lg-wp-note">${isNum(pre) ? `Before kickoff: ${esc(pre >= 0.5 ? G.home.nick : G.away.nick)} ${pct(Math.max(pre, 1 - pre))}.` : ""}${isNum(since) && Math.abs(since) >= 0.005 ? ` Since then, ${esc(since > 0 ? G.home.nick : G.away.nick)} ${dpct(Math.abs(since))}.` : ""}</p>`}
      </div>` : "";
  return `
      ${heroSide(G, G.away)}
      <div class="lg-mid">
        <span class="lg-clock">${statusLine(G)}</span>
        ${dd ? `<span class="lg-dd${red ? " red" : ""}">${esc(dd)}</span>` : G.state === "pre" && G.venue ? `<span class="small faint">${esc(G.venue)}</span>` : ""}
        ${G.state !== "pre" && G.home.lines.length ? lineScore(G) : ""}
      </div>
      ${heroSide(G, G.home)}
      ${wpLine}`;
}
function spotText(G, e) {
  if (e.yl === 50) return "midfield";
  const own = e.team, opp = own === G.home.id ? G.away : G.home;
  return e.yl > 50 ? `${G.T[own].abbr} ${100 - e.yl}` : `${opp.abbr} ${e.yl}`;
}
function lineScore(G) {
  const n = Math.max(G.home.lines.length, G.away.lines.length, 4);
  const hd = Array.from({ length: n }, (_, k) => `<th>${k < 4 ? k + 1 : k === 4 ? "OT" : `${k - 3}OT`}</th>`).join("");
  const row = (t) => `<tr><th scope="row">${esc(t.abbr)}</th>${Array.from({ length: n }, (_, k) => `<td>${esc(t.lines[k] ?? "")}</td>`).join("")}<td class="tot">${t.score}</td></tr>`;
  return `<table class="lg-lines" aria-label="Score by quarter"><thead><tr><th></th>${hd}<th class="tot">T</th></tr></thead><tbody>${row(G.away)}${row(G.home)}</tbody></table>`;
}

// the win probability chart: the visitors' chance on top and the home team's below, the same order as the score,
// the whole game across
function wpChart(el, G) {
  const pts = G.points;
  if (pts.length < 2) { el.innerHTML = `<p class="faint small lg-empty">${G.state === "pre" ? "The chart starts at kickoff." : "Waiting for the first plays."}</p>`; return; }
  const nOT = Math.max(0, G.q - 4, ...pts.map((p) => (p.t > 3600 ? Math.ceil((p.t - 3600) / G.otLen) : 0)));
  const T = 3600 + nOT * G.otLen;
  const W = Math.round(clamp(el.clientWidth || 720, 280, 1100)), H = W < 520 ? 210 : 260, P = { l: 40, r: 10, t: 14, b: 26 };
  const x = (t) => P.l + (clamp(t, 0, T) / T) * (W - P.l - P.r);
  const y = (w) => P.t + w * (H - P.t - P.b);   // w is the home team's chance, so the home side is the lower half
  const y50 = y(0.5);
  const line = pts.map((p, i) => `${i ? "L" : "M"}${x(p.t).toFixed(1)},${y(p.wp).toFixed(1)}`).join("");
  const area = `${line}L${x(pts[pts.length - 1].t).toFixed(1)},${y50}L${x(pts[0].t).toFixed(1)},${y50}Z`;
  const qs = [];
  for (let k = 1; k * 900 < 3600 || (k - 4) * G.otLen + 3600 < T; k++) { const t = k <= 4 ? k * 900 : 3600 + (k - 4) * G.otLen; if (t < T) qs.push(t); }
  const qLab = [...Array(4).keys()].map((k) => `<text x="${x(k * 900 + 450)}" y="${H - 7}" text-anchor="middle">${ord(k + 1)}</text>`).join("")
    + [...Array(nOT).keys()].map((k) => `<text x="${x(3600 + (k + 0.5) * G.otLen)}" y="${H - 7}" text-anchor="middle">${k ? `${k + 1}OT` : "OT"}</text>`).join("");
  const grid = [0.25, 0.75].map((w) => `<line class="grid-line" x1="${P.l}" x2="${W - P.r}" y1="${y(w)}" y2="${y(w)}"/><text x="${P.l - 7}" y="${y(w) + 4}" text-anchor="end" class="${w > 0.5 ? "th" : "ta"}">75%</text>`).join("")
    + `<line class="mid-line" x1="${P.l}" x2="${W - P.r}" y1="${y50}" y2="${y50}"/><text x="${P.l - 7}" y="${y50 + 4}" text-anchor="end">50%</text>`
    + qs.map((t) => `<line class="q-line" x1="${x(t)}" x2="${x(t)}" y1="${P.t}" y2="${H - P.b}"/>`).join("");
  const marks = pts.filter((p) => p.score).map((p) => `<circle class="score-pt ${sideCls(G, p.score)}" cx="${x(p.t).toFixed(1)}" cy="${y(p.wp).toFixed(1)}" r="3.6"/>`).join("");
  const lastP = pts[pts.length - 1];
  const now = G.state === "in" ? `<circle class="now-ring" cx="${x(lastP.t)}" cy="${y(lastP.wp)}" r="9"/><circle class="now-pt" cx="${x(lastP.t)}" cy="${y(lastP.wp)}" r="4.2"/>` : "";
  const lab = (t, top) => `<g class="wp-team ${t === G.home ? "h" : "a"}"><text x="${P.l + 8}" y="${top ? P.t + 15 : H - P.b - 8}">${esc(t.nick)}</text></g>`;
  const end = pts[pts.length - 1];
  el.innerHTML = `<svg viewBox="0 0 ${W} ${H}" class="wp-svg" role="img" aria-label="${esc(`Win probability through the game. ${G.home.nick} ${pct(end.wp)}, ${G.away.nick} ${pct(1 - end.wp)}${G.final ? " at the end" : " now"}.`)}">
      <defs><clipPath id="wp-top"><rect x="0" y="0" width="${W}" height="${y50}"/></clipPath><clipPath id="wp-bot"><rect x="0" y="${y50}" width="${W}" height="${H - y50}"/></clipPath></defs>
      ${grid}${qLab}
      <path d="${area}" class="wp-area a" clip-path="url(#wp-top)"/><path d="${area}" class="wp-area h" clip-path="url(#wp-bot)"/>
      <path d="${line}" class="wp-line a" clip-path="url(#wp-top)"/><path d="${line}" class="wp-line h" clip-path="url(#wp-bot)"/>
      ${lab(G.away, true)}${lab(G.home, false)}${marks}${now}
      <line class="hover-line" x1="0" x2="0" y1="${P.t}" y2="${H - P.b}" style="display:none"/>
      <circle class="hover-pt" r="4.5" style="display:none"/>
      <rect class="wp-hit" x="${P.l}" y="0" width="${W - P.l - P.r}" height="${H}" fill="transparent"/></svg>`;
  const svg = $("svg", el), hit = $(".wp-hit", el), hl = $(".hover-line", el), hp = $(".hover-pt", el);
  const move = (e) => {
    const b = svg.getBoundingClientRect(), t = ((((e.clientX - b.left) / b.width) * W - P.l) / (W - P.l - P.r)) * T;
    let best = pts[0];
    for (const p of pts) if (p.t <= t) best = p;     // the latest state at that point in the game
    hl.setAttribute("x1", x(best.t)); hl.setAttribute("x2", x(best.t)); hl.style.display = "";
    hp.setAttribute("cx", x(best.t)); hp.setAttribute("cy", y(best.wp)); hp.setAttribute("class", `hover-pt ${best.wp >= 0.5 ? "h" : "a"}`); hp.style.display = "";
    const pl = best.play, hsc = pl ? pl.hs1 : 0, asc = pl ? pl.as1 : 0;
    const when = best.end ? "Final" : pl ? `${qName(pl.q)} ${esc(pl.clk || "")}` : "Kickoff";
    showTip(`<div class="wp-tip"><div class="wp-tip-h"><b>${when}</b><span class="faint">${esc(G.away.abbr)} ${asc}, ${esc(G.home.abbr)} ${hsc}</span></div>
        <div class="wp-tip-p"><span class="${best.wp >= 0.5 ? "h" : "a"}">${esc(best.wp >= 0.5 ? G.home.nick : G.away.nick)} ${pct(Math.max(best.wp, 1 - best.wp))}</span></div>
        ${pl && !best.end ? `<div class="wp-tip-t">${esc(cleanText(pl.text).slice(0, 180))}</div>` : ""}</div>`, e);
  };
  const out = () => { hl.style.display = hp.style.display = "none"; hideTip(); };
  hit.addEventListener("pointermove", move);
  hit.addEventListener("pointerdown", (e) => { move(e); });
  hit.addEventListener("pointerleave", out);
  hit.addEventListener("pointercancel", out);
}

function swingsHTML(G) {
  const top = G.plays.filter((p) => isNum(p.dwp)).sort((a, b) => Math.abs(b.dwp) - Math.abs(a.dwp)).slice(0, 5);
  if (!top.length) return `<p class="faint small">Nothing yet.</p>`;
  return `<ol class="swings">${top.map((p) => {
    const t = p.dwp > 0 ? G.home : G.away;
    return `<li><span class="sw-amt ${sideCls(G, t.id)}">${dpct(Math.abs(p.dwp)).replace("+", "")}<span class="sw-who">${esc(t.abbr)}</span></span>
        <span class="sw-body"><span class="small faint">${qName(p.q)} ${esc(p.clk || "")}${p.valid ? ` · ${playDD(p)}` : ""}</span><span class="sw-text">${esc(cleanText(p.text))}</span></span></li>`;
  }).join("")}</ol>`;
}

function numbersHTML(G, S) {
  const a = S.tm[G.away.id], h = S.tm[G.home.id];
  if (!a.n && !h.n) return `<p class="faint small">Nothing yet.</p>`;
  const per = (t, k, n) => (t[n] ? t[k] / t[n] : null);
  const rows = [
    ["EPA per play", per(a, "epa", "n"), per(h, "epa", "n"), (v) => sgn(v, 2), "Expected points added per pass or run. Higher is better for the offense."],
    ["Success rate", per(a, "succ", "n"), per(h, "succ", "n"), (v) => pct(v), "Share of plays that added expected points."],
    ["EPA per dropback", per(a, "dbE", "db"), per(h, "dbE", "db"), (v) => sgn(v, 2), "Passes, sacks, and scrambles."],
    ["EPA per run", per(a, "ruE", "ru"), per(h, "ruE", "ru"), (v) => sgn(v, 2), "Designed runs."],
    ["Yards per play", per(a, "yds", "n"), per(h, "yds", "n"), (v) => fmt(v, 1), "Passes and runs."],
    ["Explosive plays", a.expl, h.expl, (v) => String(v), "Passes of 20 yards or more and runs of 10 or more."],
    ["Turnovers", a.to, h.to, (v) => String(v), "Interceptions and lost fumbles."],
  ];
  const better = (k, va, vh) => (!isNum(va) || !isNum(vh) || va === vh ? "" : (k === "Turnovers" ? va < vh : va > vh) ? "a" : "h");
  return `<table class="lg-num"><thead><tr><th class="l" scope="col"><span class="sr">Stat</span></th><th scope="col">${logo(G.away)}<span class="sr">${esc(G.away.nick)}</span></th><th scope="col">${logo(G.home)}<span class="sr">${esc(G.home.nick)}</span></th></tr></thead><tbody>
      ${rows.map(([k, va, vh, f, tipT]) => { const b = better(k, va, vh); return `<tr><th class="l" scope="row" title="${esc(tipT)}">${k}</th><td class="${b === "a" ? "lead a" : ""}">${isNum(va) ? f(va) : "–"}</td><td class="${b === "h" ? "lead h" : ""}">${isNum(vh) ? f(vh) : "–"}</td></tr>`; }).join("")}
      </tbody></table><p class="note">Plays: ${a.n} for ${esc(G.away.abbr)}, ${h.n} for ${esc(G.home.abbr)}. Passes and runs only, without kneel-downs and spikes.</p>`;
}

function playersHTML(G, S) {
  const ps = S.players.filter((p) => p.db + p.ru + p.tg >= 3).sort((a, b) => b.epa - a.epa);
  if (!ps.length) return `<p class="faint small">Nothing yet.</p>`;
  const role = (p) => { const r = [["db", "dropback"], ["ru", "run"], ["tg", "target"]].filter(([k]) => p[k]).sort((a, b) => p[b[0]] - p[a[0]]); return r.map(([k, l]) => `${p[k]} ${l}${p[k] === 1 ? "" : "s"}`).join(", "); };
  const row = (p) => `<tr><td class="l"><span class="teamcell">${logo(G.T[p.team])}<span class="nm"><b>${esc(p.name)}</b></span></span></td><td class="l faint small hide-xs">${role(p)}</td><td class="num"><b class="${p.epa >= 0 ? "pos" : "neg"}">${sgn(p.epa, 1)}</b></td></tr>`;
  const best = ps.slice(0, 6), worst = ps.length > 8 ? ps.slice(-2) : [];
  return `<table class="lg-pl"><thead><tr><th class="l" scope="col">Player</th><th class="l hide-xs" scope="col">Plays</th><th scope="col" title="Total expected points added on the player's dropbacks, runs, and targets.">EPA</th></tr></thead>
      <tbody>${best.map(row).join("")}${worst.length ? `<tr class="gap"><td colspan="3"></td></tr>${worst.map(row).join("")}` : ""}</tbody></table>
      <p class="note">Total EPA on each player's dropbacks, runs, and targets. A completion counts for both the passer and the receiver.</p>`;
}

function drivesHTML(G, open) {
  const curId = G.state === "in" && G.drives.length ? G.drives[G.drives.length - 1].id : null;
  const out = [];
  for (let di = G.drives.length - 1; di >= 0; di--) {
    const d = G.drives[di], t = G.T[d.team];
    const real = d.plays.filter((p) => p.kind !== "other");
    const v = real.filter((p) => isNum(p.dwp));
    let dw = v.length ? v.reduce((a, p) => a + p.dwp, 0) : null;
    if (isNum(dw) && t && t.side === "away") dw = -dw;
    const isCur = d.id === curId && !d.result;   // ESPN names the result as soon as the drive ends
    const res = isCur ? "In progress" : d.result;
    const pts = d.plays.reduce((s, p) => s + (p.hs1 - p.hs0) + (p.as1 - p.as0), 0);
    const tag = d.isScore || pts > 0 ? "dr-score" : /interception|fumble|downs|safety/i.test(res) ? "dr-lost" : "";
    const rows = d.plays.map((p) => {
      if (p.kind === "other") return `<li class="pl other"><span class="pl-when mono">${esc(p.clk || "")}</span><span class="pl-text">${esc(cleanText(p.text) || p.ttext)}</span></li>`;
      const dwOff = isNum(p.dwp) && t ? (t.side === "home" ? p.dwp : -p.dwp) : null;   // the drive team's view, so the rows add up to the drive
      const big = isNum(p.dwp) && Math.abs(p.dwp) >= 0.08;   // tinted with the color of the team it helped
      return `<li class="pl${p.hs1 !== p.hs0 || p.as1 !== p.as0 ? " scoring" : ""}${big ? ` big ${p.dwp > 0 ? "h" : "a"}` : ""}">
          <span class="pl-when mono">${esc(p.clk || "")}${p.valid ? `<span>${playDD(p)}</span>` : ""}</span>
          <span class="pl-text">${esc(cleanText(p.text) || p.ttext)}</span>
          <span class="pl-epa num ${isNum(p.epa) ? (p.epa >= 0 ? "pos" : "neg") : ""}" title="Expected points added">${isNum(p.epa) ? sgn(p.epa, 1) : ""}</span>
          <span class="pl-wp num ${isNum(dwOff) ? (dwOff > 0.004 ? "up" : dwOff < -0.004 ? "dn" : "") : ""}" title="Change in ${esc(t ? t.nick : "the offense")}'s win probability">${isNum(dwOff) ? dpct(dwOff) : ""}</span></li>`;
    }).join("");
    const isOpen = open.has(d.id) || (isCur && !open.has("x" + d.id));
    out.push(`<details class="drive ${tag}${t ? ` s-${t.side === "home" ? "h" : "a"}` : ""}${isCur ? " cur" : ""}" data-id="${esc(d.id)}"${isOpen ? " open" : ""}>
        <summary>${t ? logo(t) : `<span class="logo"></span>`}<span class="dr-main"><b>${esc(res || "Drive")}</b><span class="small faint">${esc([d.desc.replace(/, /g, " · "), d.q ? `${qName(d.q)} ${d.clk || ""}` : ""].filter(Boolean).join(" · "))}</span></span>
          ${isNum(dw) ? `<span class="dr-wp num ${dw > 0.004 ? "up" : dw < -0.004 ? "dn" : ""}" title="Change in ${esc(t ? t.nick : "the offense")}'s win probability over the drive">${dpct(dw)}</span>` : "<span></span>"}<span class="chev" aria-hidden="true"></span></summary>
        <ol class="pls">${rows}</ol></details>`);
  }
  return out.join("") || `<p class="faint small" style="padding:14px 18px">No plays yet.</p>`;
}

function pregameHTML(G) {
  const g = G.pg;
  if (!g) return "";
  const h = G.home, a = G.away, fav = g.p_home >= 0.5 ? h : a;
  const sc = isNum(g.pts_home) ? `${esc(a.abbr)} ${Math.round(g.pts_away)}, ${esc(h.abbr)} ${Math.round(g.pts_home)}` : "";
  const lab = h.site && a.site ? `<a class="lab-a small" href="${labHref(h.site.team, a.site.team, G.neutral ? "n" : "a", G.stype === 3)}">${LAB_ICON}Matchup Lab →</a>` : "";
  const qbs = g.qb_away && g.qb_home ? `<p class="small muted" style="margin:6px 0 0">Expected quarterbacks: ${esc(g.qb_away)} and ${esc(g.qb_home)}.</p>` : "";
  const wx = g.wx ? `<p class="small muted" style="margin:6px 0 0">${g.wx.in ? "Indoors." : `${g.wx.src === "o" ? "Weather" : "Forecast"} at kickoff: ${esc(wxText(g.wx))}.`}</p>` : "";
  return `<div class="card lg-pre"><h2>Before kickoff</h2>
      <p style="margin:0">${esc(fav.nick)} by ${fmt(Math.abs(g.margin), 1)}${sc ? `, ${sc}` : ""}. ${esc(fav.nick)} ${pct(Math.max(g.p_home, 1 - g.p_home))} to win.</p>${qbs}${wx}
      <div class="g-foot" style="margin-top:10px"><span class="small faint">The game model's forecast, made before kickoff.</span>${lab}</div></div>`;
}

// ---------------------------------------------------------------- the page
const POLL = { in: 20000, pre: 60000 };
async function viewGame(id) {
  const [games] = await Promise.all([get("games.json", true), liveModel()]);
  const pg = games ? [...games.upcoming, ...games.results].find((g) => String(g.id) === String(id)) || null : null;
  let G = null, timer = 0, ticker = 0, fails = 0, lastOk = 0, alive = true, ro = null;
  const open = new Set();   // drives the reader opened ("x"+id: the drive in progress, closed by the reader)
  const fetchGame = async () => {
    const r = await fetch(`${FEED}/summary?event=${encodeURIComponent(id)}`);
    if (!r.ok) throw new Error(`HTTP ${r.status}`);
    return r.json();
  };
  app.innerHTML = `<div class="loading">${art("mark")}<span>Loading the game…</span></div>`;
  const draw = (js) => {
    const prev = G;
    G = readGame(js, pg);
    const S = liveStats(G);
    const title = `${G.away.abbr} ${G.state === "pre" ? "at" : `${G.away.score}, ${G.home.abbr} ${G.home.score}`}${G.state === "pre" ? ` ${G.home.abbr}` : ""}`;
    document.title = `${G.state === "in" ? "● " : ""}${title} · ${G.state === "post" ? "Final" : G.state === "in" ? `${qName(G.q)} ${G.status.displayClock || ""}` : LG} · hike2vec`;
    if (!prev) {
      app.innerHTML = `<div class="lg-page" data-tc="${esc(tcPair(G.away, G.home, G.neutral ? "" : "2"))}">
          <div class="lg-top"><a class="back" href="#/games">← Games</a><span class="lg-state" id="lg-state"></span></div>
          <section class="card lg-hero" id="lg-hero" aria-label="Score"></section>
          <div class="sr" aria-live="polite" id="lg-say"></div>
          <div class="lg-grid">
            <div class="lg-main">
              <div class="card lg-chart-card" ${LIVE ? "" : "hidden"}><div class="section-head"><h2>Win probability</h2><span class="small faint">Before every play · <a href="#/method?card=wp">how it works</a></span></div><div class="chart" id="lg-chart"></div></div>
              <div class="card flush lg-drives lg-ingame"><div class="section-head lg-pad"><h2>Drives</h2><span class="small faint lg-legend"><span>EPA: expected points added</span><span>%: change in the driving team's win chance</span></span></div><div id="lg-drives"></div></div>
            </div>
            <aside class="lg-side-col">
              <div class="card lg-ingame" data-live="1"><h2>Biggest swings</h2><div id="lg-swings"></div></div>
              <div class="card lg-ingame"><h2>By the numbers</h2><div id="lg-nums"></div></div>
              <div class="card lg-ingame"><h2>Players</h2><div id="lg-players"></div></div>
              <div id="lg-pre"></div>
            </aside>
          </div></div>`;
      $("#lg-drives").addEventListener("toggle", (e) => {
        const d = e.target.closest && e.target.closest("details.drive"); if (!d) return;
        const cur = d.classList.contains("cur");
        if (cur) { if (d.open) open.delete("x" + d.dataset.id); else open.add("x" + d.dataset.id); }
        else if (d.open) open.add(d.dataset.id); else open.delete(d.dataset.id);
      }, true);
    }
    $$(".lg-ingame").forEach((el) => { el.hidden = G.state === "pre" || (el.dataset.live && !LIVE); });
    const was = $$("#lg-hero .lg-bar i").map((i) => i.style.width);
    $("#lg-hero").innerHTML = heroHTML(G);
    const bar = $$("#lg-hero .lg-bar i");     // the bar moves from where it was
    if (was.length === 2 && bar.length === 2) {
      const now = bar.map((i) => i.style.width);
      bar.forEach((i, k) => { i.style.width = was[k]; });
      requestAnimationFrame(() => requestAnimationFrame(() => bar.forEach((i, k) => { i.style.width = now[k]; })));
    }
    $("#lg-hero").classList.toggle("is-live", G.state === "in");
    if (prev) for (const t of ["home", "away"]) if (prev[t].score !== G[t].score) { const el = $(`.lg-score[data-side="${t}"]`); if (el) { el.classList.add("bump"); } }
    if (LIVE) { wpChart($("#lg-chart"), G); $("#lg-swings").innerHTML = swingsHTML(G); }
    if (LIVE && !prev && window.ResizeObserver) {   // redraw the chart when its width changes (rotation, window resize)
      let w0 = $("#lg-chart").clientWidth, rt = 0;
      ro = new ResizeObserver(() => { const w = $("#lg-chart") && $("#lg-chart").clientWidth; if (w && Math.abs(w - w0) > 8) { w0 = w; clearTimeout(rt); rt = setTimeout(() => G && wpChart($("#lg-chart"), G), 120); } });
      ro.observe($("#lg-chart"));
    }
    $("#lg-nums").innerHTML = numbersHTML(G, S);
    $("#lg-players").innerHTML = playersHTML(G, S);
    $("#lg-drives").innerHTML = drivesHTML(G, open);
    $("#lg-pre").innerHTML = pregameHTML(G);
    if (prev && (prev.home.score !== G.home.score || prev.away.score !== G.away.score || prev.state !== G.state)) {
      $("#lg-say").textContent = `${G.away.nick} ${G.away.score}, ${G.home.nick} ${G.home.score}. ${statusLine(G).replace(/<[^>]+>/g, "")}.`;
    }
    lastOk = Date.now(); fails = 0; stamp();
  };
  const stamp = () => {
    const el = $("#lg-state"); if (!el || !G) return;
    if (G.state === "post") { el.innerHTML = `<span class="pill final-pill">Final</span>`; return; }
    const ago = Math.round((Date.now() - lastOk) / 1000);
    const live = G.state === "in";
    el.innerHTML = `${live ? `<span class="live-pill"><i></i>Live</span>` : `<span class="pill">Not started</span>`}<span class="small faint">${fails ? "Reconnecting…" : `Updated ${ago < 5 ? "just now" : ago < 60 ? `${ago}s ago` : `${Math.round(ago / 60)} min ago`}`}</span>`;
  };
  const schedule = () => {
    clearTimeout(timer);
    if (!alive || !G || G.state === "post" || document.hidden) return;
    timer = setTimeout(tick, (POLL[G.state] || 60000) * (fails ? Math.min(2 ** fails, 6) : 1));
  };
  const tick = async () => {
    try { draw(await fetchGame()); } catch (e) { fails++; stamp(); }
    schedule();
  };
  const onVis = () => { if (!document.hidden && G && G.state !== "post" && Date.now() - lastOk > 10000) tick(); else schedule(); };
  try {
    draw(await fetchGame());
  } catch (e) {
    app.innerHTML = `<div class="lg-top"><a class="back" href="#/games">← Games</a></div><div class="card">Couldn't load this game (${esc(e.message)}). <a href="#/games">Back to Games</a></div>`;
    return;
  }
  document.addEventListener("visibilitychange", onVis);
  ticker = setInterval(stamp, 5000);
  schedule();
  onLeave(() => { alive = false; if (ro) ro.disconnect(); clearTimeout(timer); clearInterval(ticker); document.removeEventListener("visibilitychange", onVis); });
}

export { qName, FOOTBALL, viewGame };
