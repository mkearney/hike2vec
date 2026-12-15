// EPA per play: every team's offense against its defense on one chart, a logo per team and four quadrants. The Ratings
// page links here. The numbers are the ratings table's (ratings.json): EPA per play compared with the league average
// (FBS in college) and adjusted for opponents. Defense runs upside down, so up and to the right is better on both.
//
// The chart is drawn at the box's real width in pixels (a phone gets a taller one) and again when that width changes.
// The SVG holds the quadrants, grid, and axes; the logos are links laid over it, so they use the site's logo files and
// swap with the theme like every other logo (colors.js relogo). The pointer finds the nearest logo, not only the one
// under it, which matters when 138 FBS logos overlap.

import { $, $$, esc, isNum, sgn, ord, slugify, stamp, pctRank, heat, clamp, onLeave, go } from "./util.js";
import { app, CFB, href } from "./league.js";
import { logo } from "./colors.js";
import { showTip, hideTip } from "./tooltip.js";
import { seg, onSeg } from "./controls.js";
import { sortTable } from "./tables.js";
import { RATINGS, confSelect, inConf, teamLink } from "./data.js";

// [offense key, defense key, label, unit]
const MODES = {
  all: ["epa_o", "epa_d", "All plays", "per play"],
  pass: ["pass_o", "pass_d", "Passing", "per dropback"],
  run: ["rush_o", "rush_d", "Running", "per designed run"],
};
const E = { mode: "all", conf: CFB ? "FBS" : "", q: "", sort: "net", dir: -1 };
let active = null, lastPointer = "mouse";

async function viewEpa() {
  const r = RATINGS;
  app.innerHTML = `
      <div class="page-head"><div><div class="title-row"><h1>EPA per play</h1>${stamp([`${r.season} · ${esc(r.label)}`], r.updated)}</div>
        <p class="sub">Every team's offense against its defense. EPA (expected points added) is how much a play changes the points a team can expect to score. Both sides are adjusted for opponents.</p></div></div>
      <div class="controls">
        ${seg("qmode", Object.entries(MODES).map(([k, m]) => [k, m[2]]), E.mode)}
        ${confSelect("qconf", E.conf, r.teams)}
        <input type="search" id="qq" placeholder="Find a team…" value="${esc(E.q)}" aria-label="Find a team">
      </div>
      <div class="card qd-card"><div class="qd" id="qd"></div><p class="note" id="qnote"></p></div>
      <details class="section fold"><summary>Every team's numbers</summary><div class="card flush tbl-wrap qd-tbl"><table id="qtbl"></table></div></details>`;
  onSeg("qmode", (v) => { E.mode = v; draw(); });
  $("#qconf").addEventListener("change", (e) => { E.conf = e.target.value; draw(); });
  $("#qq").addEventListener("input", (e) => { E.q = e.target.value; mark(); });
  const box = $("#qd");
  box.addEventListener("pointerdown", (e) => { lastPointer = e.pointerType || "mouse"; });
  box.addEventListener("pointermove", (e) => { if (e.pointerType === "mouse") point(nearest(e), e); });
  box.addEventListener("pointerleave", (e) => { if (e.pointerType === "mouse") point(null); });
  // a tap on a phone shows the team first; a second tap on it opens the team page
  box.addEventListener("click", (e) => {
    if (lastPointer === "mouse") return;
    const a = nearest(e);
    if (!a) { point(null); return; }
    if (a !== active) { e.preventDefault(); point(a, e); }
    else go(a.getAttribute("href"));
  });
  // the keyboard: a logo in focus shows its numbers (a tap focuses the link too, but that one waits for the click)
  box.addEventListener("focusin", (e) => {
    const a = e.target.closest(".qd-pt");
    if (a && a.matches(":focus-visible")) { const b = a.getBoundingClientRect(); point(a, { clientX: b.right, clientY: b.bottom }); }
  });
  box.addEventListener("focusout", (e) => { if (e.target.matches(":focus-visible")) point(null); });
  const away = () => { if (active) point(null); };
  addEventListener("scroll", away, { passive: true });
  let w = 0;
  const ro = new ResizeObserver(() => { if (Math.abs(box.clientWidth - w) > 1) { w = box.clientWidth; drawChart(); } });
  ro.observe(box);
  onLeave(() => { ro.disconnect(); removeEventListener("scroll", away); active = null; });
  draw();
}

const shown = () => {
  const [ko, kd] = MODES[E.mode];
  return RATINGS.teams.filter((t) => inConf(t, E.conf) && isNum(t[ko]) && isNum(t[kd]));
};
function draw() { drawChart(); drawTable(); }

// round steps for an axis: the smallest that gives at most n ticks
const STEPS = [0.01, 0.02, 0.025, 0.05, 0.1, 0.2, 0.25, 0.5, 1];
const stepFor = (lo, hi, n) => STEPS.find((s) => (hi - lo) / s <= n) || 1;
const ticks = (lo, hi, s) => { const out = []; for (let k = Math.ceil(lo / s - 1e-9); k * s <= hi + 1e-9; k++) out.push(+(k * s).toFixed(4)); return out; };
const tickLab = (v, s) => (v === 0 ? "0" : sgn(v, s < 0.05 ? 3 : 2));

function drawChart() {
  const box = $("#qd");
  if (!box) return;
  const [ko, kd, , unit] = MODES[E.mode];
  const rows = shown(), n = rows.length, W = Math.round(box.clientWidth);
  if (!W) return;
  if (!n) { box.innerHTML = `<p class="faint">No teams to show.</p>`; return; }
  const narrow = W < 560;
  const H = Math.round(narrow ? Math.min(W * 1.12, 600) : clamp(W * 0.62, 400, 700));
  const P = { l: narrow ? 52 : 60, r: 8, t: 8, b: narrow ? 42 : 46 };   // the left margin fits the tick labels and the axis title
  // logo size: big when there are few teams, smaller for a whole college level
  const few = n <= 40;
  const S = Math.round(clamp(W / (few ? 27 : n <= 90 ? 34 : 44), few ? 20 : 14, few ? 42 : 28));
  // the solid lines: the league average (0), or the FCS average when every team shown is FCS
  const fcs = CFB && rows.every((t) => t.conf === "FCS");
  const lvl = fcs ? RATINGS.teams.filter((t) => t.conf === "FCS" && isNum(t[ko]) && isNum(t[kd])) : null;
  const mean = (a, f) => a.reduce((s, t) => s + f(t), 0) / a.length;
  const cx = lvl ? mean(lvl, (t) => t[ko]) : 0, cy = lvl ? mean(lvl, (t) => -t[kd]) : 0;
  // y is minus the defense number: fewer points allowed is up
  const xs = rows.map((t) => t[ko]), ys = rows.map((t) => -t[kd]);
  const x0 = Math.min(cx, ...xs), x1 = Math.max(cx, ...xs), y0 = Math.min(cy, ...ys), y1 = Math.max(cy, ...ys);
  const pad = S / 2 + 4, pw = W - P.l - P.r - 2 * pad, ph = H - P.t - P.b - 2 * pad;
  const sx = (x1 - x0 || 0.1) / pw, sy = (y1 - y0 || 0.1) / ph;           // data units per pixel
  const X = (v) => P.l + pad + (v - x0) / sx, Y = (v) => H - P.b - pad - (v - y0) / sy;
  const L = P.l, R = W - P.r, T = P.t, B = H - P.b;                        // the plot's edges in pixels
  const vx0 = x0 - pad * sx, vx1 = x1 + pad * sx, vy0 = y0 - pad * sy, vy1 = y1 + pad * sy;   // and in data units
  const f = (v) => v.toFixed(1);
  let svg = `<defs><clipPath id="qclip"><rect x="${L}" y="${T}" width="${R - L}" height="${B - T}"/></clipPath></defs>`;
  // quadrants: both sides above average, tinted blue; both below, red
  const mx = X(cx), my = Y(cy);
  svg += `<rect class="q-good" x="${f(mx)}" y="${T}" width="${f(Math.max(0, R - mx))}" height="${f(Math.max(0, my - T))}"/>`
    + `<rect class="q-bad" x="${L}" y="${f(my)}" width="${f(Math.max(0, mx - L))}" height="${f(Math.max(0, B - my))}"/>`;
  // grid and tick labels
  // one step for both axes, so a grid square is the same EPA across and up
  const st = Math.max(stepFor(vx0, vx1, Math.max(5, Math.floor((R - L) / 70))), stepFor(vy0, vy1, Math.max(5, Math.floor((B - T) / 50))));
  const stx = st, sty = st;
  ticks(vx0, vx1, stx).forEach((v) => {
    svg += `<line class="grid" x1="${f(X(v))}" x2="${f(X(v))}" y1="${T}" y2="${B}"/><text class="tick" x="${f(X(v))}" y="${B + 15}" text-anchor="middle">${tickLab(v, stx)}</text>`;
  });
  ticks(vy0, vy1, sty).forEach((v) => {
    // the label is the defense's own number, so it reads −0.10 at the top
    svg += `<line class="grid" x1="${L}" x2="${R}" y1="${f(Y(v))}" y2="${f(Y(v))}"/><text class="tick" x="${L - 6}" y="${f(Y(v) + 3.5)}" text-anchor="end">${tickLab(v === 0 ? 0 : -v, sty)}</text>`;
  });
  // dashed lines of equal net EPA (offense minus defense): x + y is the same all along each one
  const nstep = stepFor(vx0 + vy0, vx1 + vy1, 9);
  svg += `<g clip-path="url(#qclip)">${ticks(vx0 + vy0, vx1 + vy1, nstep).map((c) =>
    `<line class="net" x1="${f(X(vx0))}" y1="${f(Y(c - vx0))}" x2="${f(X(vx1))}" y2="${f(Y(c - vx1))}"/>`).join("")}</g>`;
  svg += `<line class="mid" x1="${f(mx)}" x2="${f(mx)}" y1="${T}" y2="${B}"/><line class="mid" x1="${L}" x2="${R}" y1="${f(my)}" y2="${f(my)}"/>`;
  svg += `<rect class="frame" x="${L}" y="${T}" width="${R - L}" height="${B - T}"/>`;
  // quadrant names in the corners, where the quadrant has room for them
  const corner = (x, y, anchor, lines, w, h) => (w > 120 && h > 48 ? `<text class="q-lab" x="${f(x)}" y="${f(y)}" text-anchor="${anchor}">${lines.map((l, i) => `<tspan x="${f(x)}" dy="${i ? 14 : 0}">${l}</tspan>`).join("")}</text>` : "");
  svg += corner(R - 10, T + 18, "end", ["Good offense", "Good defense"], R - mx, my - T)
    + corner(L + 10, T + 18, "start", ["Bad offense", "Good defense"], mx - L, my - T)
    + corner(R - 10, B - 24, "end", ["Good offense", "Bad defense"], R - mx, B - my)
    + corner(L + 10, B - 24, "start", ["Bad offense", "Bad defense"], mx - L, B - my);
  // axis titles, each with the direction that's better
  svg += `<text class="ax" x="${narrow ? L : f((L + R) / 2)}" y="${H - 6}" text-anchor="${narrow ? "start" : "middle"}">Offense: EPA ${unit} (better →)</text>`
    + `<text class="ax" transform="translate(13 ${f((T + B) / 2)}) rotate(-90)" text-anchor="middle">Defense: EPA ${unit} allowed (better →)</text>`
    + `<text class="mark" x="${R}" y="${H - 6}" text-anchor="end">hike2vec.com</text>`;
  // logos, the best net last so they sit on top
  const net = (t) => t[ko] - t[kd];
  const pts = rows.slice().sort((a, b) => net(a) - net(b)).map((t) =>
    `<a class="qd-pt" href="${href("team", slugify(t.team))}" data-team="${esc(t.team)}" style="left:${f(X(t[ko]))}px;top:${f(Y(-t[kd]))}px;width:${S}px;height:${S}px"
      aria-label="${esc(`${t.name}: offense ${sgn(t[ko], 3)}, defense ${sgn(t[kd], 3)} allowed`)}">${logo(t, S > 30 ? "lg" : "")}</a>`).join("");
  box.style.setProperty("--qs", `${S}px`);
  box.innerHTML = `<svg width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(`Offense against defense, EPA ${unit}, ${n} teams`)}">${svg}</svg>${pts}`;
  active = null;
  mark();
  const avg = fcs ? "the FCS average" : CFB ? "the FBS average" : "the league average";
  $("#qnote").textContent = `The solid lines mark ${avg}. Net EPA is offense minus defense, and each dashed line joins spots with the same net, ${tickLab(nstep, nstep).replace("+", "")} apart.`;
}

// the search box: teams that match stand out and the rest fade
function mark() {
  const q = E.q.trim().toLowerCase();
  $$("#qd .qd-pt").forEach((a) => {
    const t = RATINGS.teams.find((x) => x.team === a.dataset.team);
    const hit = !!q && !!t && `${t.team} ${t.name} ${t.abbr || ""}`.toLowerCase().includes(q);
    a.classList.toggle("hit", hit);
    a.classList.toggle("dim", !!q && !hit);
  });
}

// the logo nearest the pointer, if it's close enough
function nearest(e) {
  const box = $("#qd");
  if (!box) return null;
  const b = box.getBoundingClientRect(), px = e.clientX - b.left, py = e.clientY - b.top;
  const reach = Math.max(18, 0.8 * parseFloat(getComputedStyle(box).getPropertyValue("--qs") || "24"));
  let best = null, bd = reach;
  $$(".qd-pt", box).forEach((a) => {
    if (a.classList.contains("dim")) return;
    const d = Math.hypot(parseFloat(a.style.left) - px, parseFloat(a.style.top) - py);
    if (d < bd) { bd = d; best = a; }
  });
  return best;
}

function point(a, e) {
  if (active && active !== a) active.classList.remove("on");
  active = a;
  if (!a) { hideTip(); return; }
  a.classList.add("on");
  const [ko, kd, , unit] = MODES[E.mode];
  const rows = shown(), t = RATINGS.teams.find((x) => x.team === a.dataset.team);
  if (!t) return;
  const rank = (k, s) => 1 + rows.filter((x) => s * (x[k] - t[k]) > 0).length;
  const nr = 1 + rows.filter((x) => x[ko] - x[kd] > t[ko] - t[kd]).length;
  showTip(`<b>${esc(t.name)}</b><br>Offense <b>${sgn(t[ko], 3)}</b> · ${ord(rank(ko, 1))}<br>Defense <b>${sgn(t[kd], 3)}</b> allowed · ${ord(rank(kd, -1))}<br>`
    + `Net <b>${sgn(t[ko] - t[kd], 3)}</b> · ${ord(nr)} of ${rows.length}<br><span style="opacity:.7">EPA ${unit}</span>`, e);
}

function drawTable() {
  const el = $("#qtbl");
  if (!el) return;
  const [ko, kd, , unit] = MODES[E.mode];
  const rows = shown();
  const net = (t) => t[ko] - t[kd];
  const cell = (f, inv) => { const dist = rows.map(f); return (t) => `<span class="heat" style="${heat(pctRank(dist, f(t)), inv)}">${sgn(f(t), 3)}</span>`; };
  const cols = [
    { k: "team", label: "Team", cls: "l", asc: true, fmt: (t) => teamLink(t.team, t) },
    { k: "o", label: "Offense", val: (t) => t[ko], fmt: cell((t) => t[ko]), title: `Expected points added ${unit} on offense, compared with the average and adjusted for opponents.` },
    { k: "d", label: "Defense", asc: true, val: (t) => t[kd], fmt: cell((t) => t[kd], true), title: `Expected points added ${unit} allowed on defense, compared with the average and adjusted for opponents. Lower is better.` },
    { k: "net", label: "Net", val: net, fmt: cell(net), title: "Offense minus defense." },
  ];
  sortTable(el, rows, cols, E, drawTable);
}

export { viewEpa };
