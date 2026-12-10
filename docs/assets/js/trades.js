// The Trades page (NFL): pick two or three teams, move players and draft picks between them, and see what the trade
// does to each team. Strength comes from the game model itself (model.js): a trade moves the starting quarterback's
// value and the healthy roster value, the two model inputs that depend on who is on the roster (hike2vec/trades.py).
// The trade lives in the URL, so a link opens the same trade.

import { $, $$, esc, isNum, fmt, sgn as sgn0, stamp, slugify, clamp } from "./util.js";
import { app } from "./league.js";
import { logo, tcOf, tcPair } from "./colors.js";
import { get, TEAMS, RATINGS } from "./data.js";
import { loadModel, predict, teamVec } from "./model.js";
import { strip } from "./matchup.js";

const MAX_TEAMS = 3;
const ROUND = ["1st", "2nd", "3rd", "4th", "5th", "6th", "7th"];
const FUTURE_ROUNDS = 3;                   // the year after next: rounds 1 to 3 (later picks rarely move that far out)
const DEADLINE_WEEK = 10;                  // the deadline falls after week 9; trades reopen in the new league year
const money = (m) => (!isNum(m) ? "–" : Math.abs(m) >= 1 ? `$${Math.abs(m).toFixed(1)}M` : `$${Math.round(Math.abs(m) * 1000)}K`);
const smoney = (m) => (!isNum(m) ? "–" : `${m > 0.05 ? "+" : m < -0.05 ? "−" : ""}${money(m)}`);
// signed, with anything that rounds to zero shown as plain 0.0 (no "−0.0")
const sgn = (v, d = 1) => sgn0(isNum(v) && Math.abs(v) < 0.5 * 10 ** -d ? 0 : v, d);
const headshot = (id) => `https://a.espncdn.com/i/headshots/nfl/players/full/${id}.png`;

let D = null, P = {};                      // trades.json, and every player by id: {..cols, team}
const S = { teams: [], assets: [] };       // assets: {k: player id or "Team:year:round", to: team}

function load(d) {
  D = d; P = {};
  for (const [team, rows] of Object.entries(d.teams)) for (const r of rows) {
    const p = Object.fromEntries(d.cols.map((c, i) => [c, r[i]]));
    p.team = team; P[p.id] = p;
  }
}
const isPick = (k) => k.includes(":");
const pickOf = (k) => { const [team, y, r] = k.split(":"); return { team, y: +y, r: +r }; };
const pickSlot = (pk) => (pk.y === D.season + 1 ? D.slots[pk.team] : 16);
const pickNo = (pk) => (pk.r - 1) * 32 + pickSlot(pk);
const pickValue = (pk) => D.pick_value[Math.min(pickNo(pk), D.pick_value.length) - 1] || 0;
const fromOf = (a) => (isPick(a.k) ? pickOf(a.k).team : P[a.k] && P[a.k].team);

// ---------------------------------------------------------------- the URL
function readURL(params) {
  const names = Object.keys(TEAMS);
  S.teams = (params.get("t") || "").split(",").filter((t) => TEAMS[t] && D.teams[t]).slice(0, MAX_TEAMS);
  const top = RATINGS.teams.map((t) => t.team);
  while (S.teams.length < 2) S.teams.push(top.find((t) => !S.teams.includes(t)) || names[0]);
  S.assets = (params.get("a") || "").split(",").filter(Boolean).map((s) => { const [k, to] = s.split("~"); return { k, to }; })
    .filter((a) => (isPick(a.k) ? D.teams[pickOf(a.k).team] : P[a.k]) && S.teams.includes(fromOf(a)));
  S.assets.forEach((a) => { if (!S.teams.includes(a.to) || a.to === fromOf(a)) a.to = S.teams.find((t) => t !== fromOf(a)); });
}
function writeURL() {
  const a = S.assets.map((x) => `${x.k}~${x.to}`).join(",");
  history.replaceState(null, "", `#/trades?t=${S.teams.map(encodeURIComponent).join(",")}${a ? `&a=${encodeURIComponent(a)}` : ""}`);
}

// ---------------------------------------------------------------- what the trade does
// healthy roster value as the model computes it (hike2vec/roster.py): the top shares among non-quarterbacks on the
// 53-man roster, minus the shares of players listed Out or Doubtful
function rosterValue(list) {
  const on = list.filter((p) => p.share !== null && p.on53);
  const top = on.map((p) => p.share).sort((x, y) => y - x).slice(0, D.top).reduce((s, v) => s + v, 0);
  return top - on.filter((p) => p.out).reduce((s, p) => s + p.share, 0);
}
// the starter: the expected starter stays unless a quarterback who rates higher arrives; one who leaves is replaced
// by the best quarterback left
function starterValue(team, list, base) {
  const qbs = list.filter((p) => p.pos === "QB" && isNum(p.qb));
  const start = RATINGS.teams.find((t) => t.team === team)?.qb_id;
  const stays = list.some((p) => p.id === start);
  const best = qbs.reduce((m, p) => Math.max(m, p.qb), -Infinity);
  if (stays) return Math.max(base, best);
  return isFinite(best) ? best : -0.30;
}
function evaluate() {
  const before = {}, after = {}, out = {};
  for (const t of S.teams) {
    const now = D.teams[t].map((r) => P[r[0]]);
    const gone = new Set(S.assets.filter((a) => !isPick(a.k) && fromOf(a) === t).map((a) => a.k));
    const inc = S.assets.filter((a) => !isPick(a.k) && a.to === t).map((a) => P[a.k]);
    const next = now.filter((p) => !gone.has(p.id)).concat(inc);
    const V = teamVec(t);
    const dq = starterValue(t, next, V.qb_val) - V.qb_val;
    before[t] = V;
    after[t] = { ...V, roster: V.roster + rosterValue(next) - rosterValue(now), qb_val: V.qb_val + dq, qb_delta: V.qb_delta + dq };
    const sent = S.assets.filter((a) => fromOf(a) === t), got = S.assets.filter((a) => a.to === t);
    const pl = (xs) => xs.filter((a) => !isPick(a.k)).map((a) => P[a.k]);
    const pk = (xs) => xs.filter((a) => isPick(a.k)).map((a) => pickValue(pickOf(a.k)));
    const sum = (xs, f) => xs.reduce((s, x) => s + (f(x) || 0), 0);
    out[t] = {
      sent, got, dq,
      imp: sum(pl(got), (p) => p.imp) - sum(pl(sent), (p) => p.imp),
      room0: sum(pl(sent), (p) => (p.cap0 || 0) - (p.dead || 0)) - sum(pl(got), (p) => (p.cap0 || 0) - (p.pro0 || 0)),
      room1: sum(pl(sent), (p) => p.cap1) - sum(pl(got), (p) => (p.cap1 || 0) - (p.pro1 || 0)),
      dead: sum(pl(sent), (p) => p.dead),
      draft: sum(pk(got), (v) => v) - sum(pk(sent), (v) => v),
    };
  }
  // every team against the rest of the league at a neutral site, before and after (the other traders change too)
  const others = Object.keys(TEAMS);
  for (const t of S.teams) {
    const run = (vecs) => {
      let m = 0, w = 0, n = 0;
      for (const o of others) {
        if (o === t) continue;
        const r = predict(t, o, "n", 0, vecs);
        m += r.margin; w += r.p; n++;
      }
      return { margin: m / n, wins: (17 * w) / n };
    };
    const a = run(before), b = run(after);
    Object.assign(out[t], { pts: b.margin - a.margin, wins0: a.wins, wins1: b.wins });
  }
  return out;
}

// ---------------------------------------------------------------- page
async function viewTrades(_, params) {
  const [d] = await Promise.all([get("trades.json"), loadModel()]);
  load(d);
  readURL(params);
  const closed = RATINGS.wk_now >= DEADLINE_WEEK;
  app.innerHTML = `
      <div class="page-head"><div class="title-row"><h1>Trades</h1>${stamp([`${D.season} league year`, closed ? `<span title="Trades reopen when the new league year starts in March">Deadline passed</span>` : ""])}</div></div>
      <div class="tr-board" id="tboard"></div>
      <div id="tres"></div>`;
  draw();
}
function draw() {
  writeURL();
  const n = S.teams.length;
  $("#tboard").style.setProperty("--n", n);
  $("#tboard").innerHTML = S.teams.map((t, i) => teamCard(t, i)).join(`<div class="tr-swap" aria-hidden="true">${SWAP}</div>`)
    + (n < MAX_TEAMS ? `<button class="tr-add" id="tadd" title="Add a third team">${PLUS}<span>Team</span></button>` : "");
  wire();
  drawResult();
}
const SWAP = `<svg viewBox="0 0 24 24"><path d="M4 8h14l-4-4M20 16H6l4 4"/></svg>`;
const PLUS = `<svg viewBox="0 0 24 24"><path d="M12 5v14M5 12h14"/></svg>`;
const XMARK = `<svg viewBox="0 0 24 24"><path d="M6 6l12 12M18 6L6 18"/></svg>`;

function assetRow(a) {
  const many = S.teams.length > 2, to = TEAMS[a.to];
  const dest = `<button class="tr-to${many ? " cyc" : ""}" data-k="${esc(a.k)}" ${many ? `title="Goes to the ${esc(to.team)}. Click to change."` : `title="To the ${esc(to.team)}"`}>${logo(to)}</button>`;
  const x = `<button class="tr-x" data-k="${esc(a.k)}" aria-label="Remove">${XMARK}</button>`;
  if (isPick(a.k)) {
    const pk = pickOf(a.k);
    return `<li class="tr-asset pick"><span class="tr-pk"><b>${pk.r}</b></span><span class="tr-nm"><span>${pk.y} ${ROUND[pk.r - 1]}</span><span class="tr-sub">${pk.y === D.season + 1 ? `No. ${pickNo(pk)}` : "Mid round"}</span></span>
      <span></span><span class="tr-num" title="Draft value: what players taken at this slot earn per year on their next contract, percent of the cap">${fmt(pickValue(pk), 1)}</span>${dest}${x}</li>`;
  }
  const p = P[a.k];
  return `<li class="tr-asset"><img class="tr-hs" src="${headshot(p.id)}" alt="" loading="lazy" onerror="this.style.visibility='hidden'">
    <span class="tr-nm"><a href="#/player/${slugify(p.team)}/${p.id}">${esc(p.name)}</a><span class="tr-sub">${esc(p.pos)}${isNum(p.age) ? ` · ${p.age}` : ""}${isNum(p.yrs) ? ` · ${p.yrs} yr${p.yrs === 1 ? "" : "s"}` : ""}</span></span>
    ${impChip(p)}<span class="tr-num" title="Cap number this season">${money(p.cap0)}</span>${dest}${x}</li>`;
}
function impChip(p) {
  if (!isNum(p.imp)) return `<span class="tr-imp none" title="No rating for this position">–</span>`;
  const a = clamp(Math.abs(p.imp) / 5, 0, 1);
  return `<span class="tr-imp" title="Impact: points per game over a backup" style="background:color-mix(in srgb, var(${p.imp >= 0 ? "--heat-pos" : "--heat-neg"}) ${Math.round(8 + a * 30)}%, transparent)">${sgn(p.imp, 1)}</span>`;
}
function teamCard(t, i) {
  const T = TEAMS[t];
  const sent = S.assets.filter((a) => fromOf(a) === t);
  const got = S.assets.filter((a) => a.to === t);
  const taken = new Set(S.assets.map((a) => a.k));
  const chip = (y, r) => { const k = `${t}:${y}:${r}`; return `<button class="tr-chip${taken.has(k) ? " on" : ""}" data-pick="${esc(k)}" title="${y} ${ROUND[r - 1]}${y === D.season + 1 ? `, projected No. ${pickNo({ team: t, y, r })}` : ""}">${r}</button>`; };
  const yrs = [[D.season + 1, D.rounds], [D.season + 2, FUTURE_ROUNDS]];
  return `<section class="card tr-team" data-tc="${esc(tcOf(T))}" data-i="${i}">
    <header class="tr-head">${logo(T, "md")}<select class="tr-pick" data-i="${i}" aria-label="Team">${Object.keys(TEAMS).sort().map((n) => `<option ${n === t ? "selected" : ""} ${S.teams.includes(n) && n !== t ? "disabled" : ""}>${esc(n)}</option>`).join("")}</select>
      ${S.teams.length > 2 ? `<button class="tr-x drop" data-i="${i}" aria-label="Remove team">${XMARK}</button>` : ""}</header>
    <ul class="tr-list">${sent.map(assetRow).join("")}</ul>
    <div class="tr-adder"><input type="search" class="tr-q" data-team="${esc(t)}" placeholder="Add a player" autocomplete="off" aria-label="Add a ${esc(t)} player"><div class="tr-opts"></div></div>
    <div class="tr-picks">${yrs.map(([y, n]) => `<div><span class="tr-y">${y}</span>${Array.from({ length: n }, (_, r) => chip(y, r + 1)).join("")}</div>`).join("")}</div>
    ${got.length ? `<div class="tr-got">${got.map((a) => isPick(a.k) ? `<span class="tr-gi" title="${esc(pickOf(a.k).team)}">${logo(TEAMS[pickOf(a.k).team])}${pickOf(a.k).y} ${ROUND[pickOf(a.k).r - 1]}</span>`
      : `<span class="tr-gi">${logo(TEAMS[P[a.k].team])}${esc(P[a.k].name)}</span>`).join("")}</div>` : ""}
    <div class="tr-out" data-team="${esc(t)}"></div>
  </section>`;
}
function wire() {
  $$("#tboard .tr-pick").forEach((s) => s.addEventListener("change", () => {
    const i = +s.dataset.i, old = S.teams[i];
    S.teams[i] = s.value;
    S.assets = S.assets.filter((a) => fromOf(a) !== old);
    S.assets.forEach((a) => { if (a.to === old) a.to = S.teams.find((t) => t !== fromOf(a)); });
    draw();
  }));
  $$("#tboard .tr-x").forEach((b) => b.addEventListener("click", () => {
    if (b.classList.contains("drop")) {
      const old = S.teams[+b.dataset.i];
      S.teams.splice(+b.dataset.i, 1);
      S.assets = S.assets.filter((a) => fromOf(a) !== old);
      S.assets.forEach((a) => { if (a.to === old) a.to = S.teams.find((t) => t !== fromOf(a)); });
    } else S.assets = S.assets.filter((a) => a.k !== b.dataset.k);
    draw();
  }));
  $$("#tboard .tr-to.cyc").forEach((b) => b.addEventListener("click", () => {
    const a = S.assets.find((x) => x.k === b.dataset.k), opts = S.teams.filter((t) => t !== fromOf(a));
    a.to = opts[(opts.indexOf(a.to) + 1) % opts.length];
    draw();
  }));
  $$("#tboard .tr-chip").forEach((b) => b.addEventListener("click", () => {
    const k = b.dataset.pick;
    if (S.assets.some((a) => a.k === k)) S.assets = S.assets.filter((a) => a.k !== k);
    else S.assets.push({ k, to: S.teams.find((t) => t !== pickOf(k).team) });
    draw();
  }));
  const add = $("#tadd");
  if (add) add.addEventListener("click", () => {
    const top = RATINGS.teams.map((t) => t.team);
    S.teams.push(top.find((t) => !S.teams.includes(t)));
    draw();
  });
  $$("#tboard .tr-q").forEach(adder);
}
// the player search: the team's roster, highest cap number first, filtered as you type
function adder(inp) {
  const team = inp.dataset.team, box = inp.nextElementSibling;
  const roster = D.teams[team].map((r) => P[r[0]]);
  const show = () => {
    const q = inp.value.trim().toLowerCase(), taken = new Set(S.assets.map((a) => a.k));
    const rows = roster.filter((p) => !taken.has(p.id) && (!q || p.name.toLowerCase().includes(q) || p.pos.toLowerCase() === q)).slice(0, q ? 30 : 12);
    box.innerHTML = rows.map((p) => `<div class="tr-opt" data-id="${p.id}"><span class="tr-nm"><span>${esc(p.name)}</span><span class="tr-sub">${esc(p.pos)}${isNum(p.yrs) ? ` · ${p.yrs} yr${p.yrs === 1 ? "" : "s"}` : ""}</span></span>${impChip(p)}<span class="tr-num">${money(p.cap0)}</span></div>`).join("")
      || `<div class="tr-opt faint">No players</div>`;
    box.classList.add("open");
  };
  inp.addEventListener("focus", show);
  inp.addEventListener("input", show);
  inp.addEventListener("blur", () => setTimeout(() => box.classList.remove("open"), 150));
  box.addEventListener("mousedown", (e) => {
    const o = e.target.closest(".tr-opt[data-id]"); if (!o) return;
    e.preventDefault();
    S.assets.push({ k: o.dataset.id, to: S.teams.find((t) => t !== team) });
    draw();
    const again = $(`#tboard .tr-q[data-team="${CSS.escape(team)}"]`); if (again) again.focus();
  });
}

// ---------------------------------------------------------------- the verdict
function drawResult() {
  const box = $("#tres");
  const idle = S.teams.filter((t) => !S.assets.some((a) => fromOf(a) === t || a.to === t));
  if (!S.assets.length || idle.length) { box.innerHTML = ""; return; }
  const R = evaluate();
  for (const t of S.teams) $(`#tboard .tr-out[data-team="${CSS.escape(t)}"]`).innerHTML = tiles(t, R[t]);
  if (S.teams.length !== 2) { box.innerHTML = ""; return; }
  // two teams: one strip of field per measure, the ball nearer the team that comes out ahead
  const [a, b] = S.teams, A = TEAMS[a], B = TEAMS[b], ra = R[a], rb = R[b];
  const row = (lab, va, vb, scale, f) => strip(lab, Math.abs(va - vb) < scale * 0.04 ? 0 : clamp((va - vb) / 2 / scale, -1, 1), f(va, vb));
  const who = (va, vb, unit) => (Math.abs(va - vb) < 1e-6 ? "Even" : `${va > vb ? a : b} ${unit(Math.abs(va - vb) / 2)}`);
  box.innerHTML = `<div class="section card fd-card" data-tc="${esc(tcPair(A, B))}"><div class="fd">
    <div class="fd-head"><span class="fd-lab"></span><div class="fd-names"><span class="a">${logo(A, "sm")}${esc(a)}</span><span class="b">${esc(b)}${logo(B, "sm")}</span></div></div>
    ${row("Wins", ra.wins1 - ra.wins0, rb.wins1 - rb.wins0, 1, (x, y) => `${a} ${sgn(x, 1)}, ${b} ${sgn(y, 1)} wins over 17 games`)}
    ${row("Player impact", ra.imp, rb.imp, 4, (x, y) => `${a} ${sgn(x, 1)}, ${b} ${sgn(y, 1)} points per game over a backup`)}
    ${row("Cap room", ra.room0, rb.room0, 25, (x, y) => `This season: ${a} ${smoney(x)}, ${b} ${smoney(y)}`)}
    ${row("Draft value", ra.draft, rb.draft, 8, (x, y) => `${who(x, y, (v) => `+${fmt(v * 2, 1)}`)}. Percent of the cap that players taken at these slots earn on their next contract`)}
  </div></div>`;
}
function tiles(t, r) {
  const tone = (v, eps) => (v > eps ? "up" : v < -eps ? "dn" : "");
  return `<div class="tr-tiles">
    <div class="tile" title="Projected wins over 17 games against the league, from the game model"><span class="k">Wins</span><span class="v num">${fmt(r.wins1, 1)}</span><span class="r"><span class="mv ${tone(r.wins1 - r.wins0, 0.05)}">${sgn(r.wins1 - r.wins0, 1)}</span> · ${sgn(r.pts, 1)} pts/g</span></div>
    <div class="tile" title="Impact of the players coming in minus the players going out, points per game over a backup"><span class="k">Player impact</span><span class="v num ${tone(r.imp, 0.05)}">${sgn(r.imp, 1)}</span><span class="r">pts/g</span></div>
    <div class="tile" title="Cap room gained this season. Players sent away leave their remaining signing bonus behind as dead money."><span class="k">Cap room</span><span class="v num ${tone(r.room0, 0.05)}">${smoney(r.room0)}</span><span class="r">${D.season + 1}: ${smoney(r.room1)}${r.dead > 0.05 ? ` · dead ${money(r.dead)}` : ""}</span></div>
    <div class="tile" title="Picks in minus picks out: what players taken at those slots earn per year on their next contract, percent of the cap"><span class="k">Draft value</span><span class="v num ${tone(r.draft, 0.05)}">${sgn(r.draft, 1)}</span><span class="r">% of cap</span></div>
  </div>`;
}

export { viewTrades };
