// Styles: the map of team identities.

import { $, $$, esc, sgn, slugify, art, go } from "./util.js";
import { app, CFB, href } from "./league.js";
import { showTip, hideTip } from "./tooltip.js";
import { seg, onSeg } from "./controls.js";
import { TEAMS, RATINGS, STYLE, style, confSelect, inConf } from "./data.js";

// ================================================================ STYLES
const SS = { blk: "offense", x: 0, y: 1, season: null, conf: CFB ? "FBS" : "" };
async function viewStyles() {
  await style();
  if (!STYLE) { app.innerHTML = `<div class="card">No style model yet.</div>`; return; }
  SS.season = SS.season || STYLE.current;
  const seasons = Object.keys(STYLE.seasons).map(Number).sort((a, b) => b - a);
  app.innerHTML = `
      <div class="page-head"><div><h1>Team styles</h1></div>${art("latent")}</div>
      <div class="controls">${seg("blk", [["offense", "Offense"], ["defense", "Defense"]], SS.blk)}
        <select id="ss" aria-label="Season">${seasons.map((s) => `<option ${s === SS.season ? "selected" : ""}>${s}</option>`).join("")}</select>
        <select id="sx" aria-label="X axis"></select><select id="sy" aria-label="Y axis"></select>${CFB ? confSelect("sconf", SS.conf, RATINGS.teams) : ""}</div>
      <div class="grid g2 top"><div class="card"><div class="map-wrap" id="map"></div></div><div id="archs"></div></div>
      <div class="section grid g3" id="dims"></div>
      <details class="section fold"><summary>How team styles work</summary><div class="prose" style="max-width:none"><p>How a team plays, separate from how well. ${CFB ? "Each team-season gets seven or eight tendencies per side of the ball from the play-by-play, like how often it throws when it doesn't have to, its pace, and its third- and fourth-down habits. Each is compared with all of Division I that season. College play-by-play doesn't record shotgun, huddles, pass depth, or run direction." : "Each team-season gets a dozen tendencies per side of the ball from the play-by-play, like how often it throws when it doesn't have to, how deep, how fast, and what it does on fourth down. Each is compared with the league that season."} A factor analysis of every team-season since 2009 boils those down to three named dimensions per side. A clustering step (k-means) sorts teams into five archetypes.</p></div></details>`;
  onSeg("blk", (v) => { SS.blk = v; drawStyles(); });
  $("#ss").addEventListener("change", (e) => { SS.season = Number(e.target.value); drawStyles(); });
  $("#sx").addEventListener("change", (e) => { SS.x = Number(e.target.value); drawStyles(); });
  $("#sy").addEventListener("change", (e) => { SS.y = Number(e.target.value); drawStyles(); });
  if (CFB) $("#sconf").addEventListener("change", (e) => { SS.conf = e.target.value; drawStyles(); });
  drawStyles();
}
// scatter labels go where they have room, outliers first; a crowded dot keeps its hover tooltip and click instead.
// Each label tries right, left, above and below its dot and is dropped if every spot hits a dot, a label or an axis title.
function placeLabels(svg, W, H, cx, cy) {
  const box = (e) => { const b = e.getBBox(); return [b.x, b.y, b.x + b.width, b.y + b.height]; };
  const taken = [...svg.querySelectorAll(":scope > text")].map(box);          // the axis titles
  const pts = [...svg.querySelectorAll(".pt")].map((g) => { const c = g.querySelector("circle"); return { t: g.querySelector("text"), x: +c.getAttribute("cx"), y: +c.getAttribute("cy") }; });
  const clash = (b) => b[0] < 2 || b[2] > W - 2 || b[1] < 2 || b[3] > H - 2
    || taken.some((o) => b[0] < o[2] && o[0] < b[2] && b[1] < o[3] && o[1] < b[3])
    || pts.some((q) => q.x + 7 > b[0] && q.x - 7 < b[2] && q.y + 7 > b[1] && q.y - 7 < b[3]);     // dot radius 6, plus its outline
  pts.sort((a, b) => Math.hypot(b.x - cx, b.y - cy) - Math.hypot(a.x - cx, a.y - cy)).forEach((p) => {
    // the label's real outline, measured at the origin: width, and how far it reaches above and below its baseline
    const bb = p.t.getBBox(), w = bb.width, up = -bb.y, down = bb.y + bb.height, mid = p.y + (up - down) / 2;
    const spot = [[p.x + 8, mid, "start", [p.x + 8, mid - up, p.x + 8 + w, mid + down]], [p.x - 8, mid, "end", [p.x - 8 - w, mid - up, p.x - 8, mid + down]],
      [p.x, p.y - 8 - down, "middle", [p.x - w / 2, p.y - 8 - down - up, p.x + w / 2, p.y - 8]],
      [p.x, p.y + 8 + up, "middle", [p.x - w / 2, p.y + 8, p.x + w / 2, p.y + 8 + up + down]]].find((s) => !clash(s[3]));
    if (!spot) { p.t.remove(); return; }
    p.t.setAttribute("x", spot[0]); p.t.setAttribute("y", spot[1]); p.t.setAttribute("text-anchor", spot[2]); p.t.removeAttribute("visibility");
    taken.push(spot[3]);
  });
}
function drawStyles() {
  const N = STYLE.names[SS.blk], key = SS.blk === "offense" ? "off" : "def", ak = SS.blk === "offense" ? "oa" : "da";
  const opts = (cur) => N.dims.map((d, i) => `<option value="${i}" ${i === cur ? "selected" : ""}>${esc(d.name)}</option>`).join("");
  $("#sx").innerHTML = opts(SS.x); $("#sy").innerHTML = opts(SS.y);
  const rows = (STYLE.seasons[SS.season] || []).filter((r) => !SS.conf || (TEAMS[r.team] && inConf(TEAMS[r.team], SS.conf)));
  const W = 520, H = 420, P = 36, sc = (v) => Math.max(-3, Math.min(3, v));
  const X = (v) => P + ((sc(v) + 3) / 6) * (W - 2 * P), Y = (v) => H - P - ((sc(v) + 3) / 6) * (H - 2 * P);
  const cols = ["#2a78d6", "#eb6834", "#0c7a0c", "#8a3ffc", "#c98500"];
  const dots = rows.map((r) => `<g class="pt" data-t="${esc(r.team)}"><circle class="dotm" cx="${X(r[key][SS.x])}" cy="${Y(r[key][SS.y])}" r="6" style="fill:${cols[r[ak]]}"/>
      <text font-size="10.5" visibility="hidden">${esc(TEAMS[r.team] ? TEAMS[r.team].abbr : r.team)}</text></g>`).join("");
  $("#map").innerHTML = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto"><g class="axis"><line x1="${P}" x2="${W - P}" y1="${Y(0)}" y2="${Y(0)}"/><line x1="${X(0)}" x2="${X(0)}" y1="${P}" y2="${H - P}"/></g>
      <text x="${W - P}" y="${Y(0) - 6}" text-anchor="end" font-size="11">${esc(N.dims[SS.x].name)} →</text><text x="${X(0) + 6}" y="${P - 8}" font-size="11">↑ ${esc(N.dims[SS.y].name)}</text>${dots}</svg>`;
  // measure once the web font is in, or the labels are sized in the fallback font and collide when it swaps
  const svg = $("#map svg");
  document.fonts.ready.then(() => { if (svg.isConnected) placeLabels(svg, W, H, X(0), Y(0)); });
  $$("#map .pt").forEach((g) => {
    const r = rows.find((x) => x.team === g.dataset.t);
    g.addEventListener("mousemove", (e) => showTip(`<b>${esc(r.team)}</b> · ${esc(N.archetypes[r[ak]].name)}<br>${N.dims.map((d, i) => `${esc(d.name)}: ${sgn(r[key][i], 2)}`).join("<br>")}`, e));
    g.addEventListener("mouseleave", hideTip);
    g.addEventListener("click", () => { go(href("team", slugify(r.team))); });
  });
  $("#archs").innerHTML = N.archetypes.map((a, i) => {
    const ts = rows.filter((r) => r[ak] === i);
    return `<div class="card" style="margin-bottom:12px"><div class="id-card" style="--c:${cols[i]};border:0;padding:0 0 0 14px;box-shadow:none"><div class="arch" style="font-size:16px">${esc(a.name)}</div><p class="desc" style="margin:2px 0 8px">${esc(a.desc)}</p></div>
        <div class="chips">${ts.map((r) => `<a class="chip" href="${href("team", slugify(r.team))}">${esc(r.team)}</a>`).join("") || `<span class="faint small">No teams this season.</span>`}</div></div>`;
  }).join("");
  const L = STYLE.loadings[SS.blk], labels = STYLE.labels[SS.blk];
  $("#dims").innerHTML = N.dims.map((d, k) => {
    const ld = L.features.map((f, j) => [f, L.loadings[k][j]]).sort((a, b) => Math.abs(b[1]) - Math.abs(a[1])).slice(0, 6);
    return `<div class="card factor-card"><h2>${esc(d.name)}</h2><p class="small muted" style="margin:0">High: ${esc(d.hi)}.<br>Low: ${esc(d.lo)}.</p><div class="loads">${ld.map(([f, v]) => `<div class="load"><span title="${esc(labels[f] || f)}">${esc(labels[f] || f)}</span><div class="bar"><i style="${v >= 0 ? `left:50%;width:${Math.min(Math.abs(v), 1) * 50}%;background:var(--accent)` : `right:50%;width:${Math.min(Math.abs(v), 1) * 50}%;background:var(--hot)`}"></i></div></div>`).join("")}</div></div>`;
  }).join("");
}

export { viewStyles };
