// Matchups: any two teams, anywhere, with what moves the forecast.

import { esc, isNum, fmt, sgn, pct, ord } from "../js/util.js";
import { CFB, app } from "../js/league.js";
import { get, rec, TEAMS, RATINGS } from "../js/data.js";
import { MODEL, loadModel, predict } from "../js/model.js";
import { field, gridiron } from "../js/field.js";
import { logoUrl, trailVars, gameVars, css } from "./colors.js";
import { versus, pick, strip, tape, whole, spread } from "./parts.js";
import { redraw, find, keep } from "./shell.js";

const clamp1 = (v) => Math.max(-1, Math.min(1, v));
const short = (t) => t.abbr || t.team;
const favored = (a, b, m) => (Math.abs(m) < 0.05 ? "Even" : `${esc(short(m > 0 ? a : b))} ${spread(m)}`);

// ---------------------------------------------------------------- the strips
// Each row is a field with a goalpost at both ends. The ball sits nearer the team the row favors, and the numbers stay in
// the hover text.
const drive = (label, f, tip) => strip(label, field(60, 60 - f * 46, f > 0.04 ? "a" : f < -0.04 ? "b" : ""), null, tip);
const WHY = { "Team strength": CFB ? "The dynamic rating, play grade, this season’s Elo, and last season’s EPA" : "The dynamic rating, play grade, and Elo",
  Quarterbacks: CFB ? "How good each starter is, and how unproven" : "", Experience: "Past seasons’ yards from players who have played this season", "Matchup network": "How the neural network’s read of these two teams moves the line" };
const forecastStrips = (a, b, r) => r.grp.map(([label, v]) => drive(label === "Matchup network" ? "Matchup model" : label, Math.abs(v) < 0.3 ? 0 : clamp1(v / 8),
  `${WHY[label] ? `${WHY[label]}. ` : ""}${Math.abs(v) < 0.05 ? "No edge" : `${(v > 0 ? a : b).team} +${fmt(Math.abs(v))} points`}.`)).join("");
// offense against defense on one stat, both ends of the field counted
const ENDS = [["Scoring", "off", "def"], ["Passing", "pass_o", "pass_d"], ["Running", "rush_o", "rush_d"], ["Play success", "sr_o", "sr_d", "Share of plays that gain enough yards to stay on schedule. "]];
function fieldStrips(a, b) {
  const all = RATINGS.teams, rank = (k, v, s) => 1 + all.filter((t) => isNum(t[k]) && s * (t[k] - v) > 0).length;
  // z-scores, not percentiles, so two top teams still pull apart. Lower is better for a defense.
  const z = (k, v) => { const xs = all.map((t) => t[k]).filter(isNum), m = xs.reduce((s, x) => s + x, 0) / xs.length; return (v - m) / (Math.sqrt(xs.reduce((s, x) => s + (x - m) ** 2, 0) / xs.length) || 1); };
  return ENDS.map(([label, ko, kd, why = ""]) => {
    const edge = (o, d) => z(ko, o[ko]) + z(kd, d[kd]), f = (edge(a, b) - edge(b, a)) / 3;   // the offense's quality plus how much the defense gives up
    const line = (o, d) => `${o.team} offense ${ord(rank(ko, o[ko], 1))}, ${d.team} defense ${ord(rank(kd, d[kd], -1))}`;
    return drive(label, Math.abs(f) < 0.06 ? 0 : clamp1(f), `${why}${line(a, b)}. ${line(b, a)}. Ranks of ${all.length}.`);
  }).join("");
}

// ---------------------------------------------------------------- the tape
const EPA = "Expected points added", SEASON = [["Offense", "off", 1, 1, "Points a game, adjusted for opponents"], ["Defense", "def", 1, -1, "Points allowed a game, adjusted for opponents"],
  ["Passing", "pass_o", 2, 1, `${EPA} per dropback`], ["Running", "rush_o", 2, 1, `${EPA} per run`], ["Pass defense", "pass_d", 2, -1, `${EPA} per dropback against it`], ["Run defense", "rush_d", 2, -1, `${EPA} per run against it`],
  ["Schedule", "sos", 1, 0, "The average Power of the opponents so far"], [CFB ? "Playoff" : "Playoffs", "p_playoffs", "%", 1, "Chance to make the playoffs"]];
function seasonTape(a, b) {
  const better = (d) => (Math.abs(d) < 1e-9 ? "" : d > 0 ? "a" : "b"), poll = (k) => (isNum(a[k]) || isNum(b[k]) ? [[k === "rank_cfp" ? "CFP ranking" : "AP poll", ...[a, b].map((t) => (isNum(t[k]) ? ord(t[k]) : "–")), better((b[k] ?? 99) - (a[k] ?? 99))]] : []);
  return tape([["Power rank", ord(a.rank), ord(b.rank), better(b.rank - a.rank), "Our ranking of every team"], ...(CFB ? [...poll("rank_cfp"), ...poll("rank_ap")] : []), ["Record", ...[a, b].map((t) => rec(t).replace(/-/g, "–")), ""],
    ...(a.qb && b.qb ? [["Quarterback", esc(a.qb), esc(b.qb), better(a.qb_val - b.qb_val), "Expected starters"]] : []),
    ...SEASON.filter(([, k]) => isNum(a[k]) && isNum(b[k])).map(([label, k, d, s, tip]) => { const f = (v) => (d === "%" ? pct(v) : d === 2 || k === "sos" ? sgn(v, d) : fmt(v, d)); return [label, f(a[k]), f(b[k]), better(s * (a[k] - b[k])), tip]; })]);
}

// ---------------------------------------------------------------- the page
// the game on the schedule between these two at this site, if there is one, so this page and Games show the same forecast
const onSchedule = (games, st) => (games ? games.upcoming : []).find((x) => (x.stype === 3 ? 1 : 0) === st.po
  && ((x.away === st.a && x.home === st.b && st.site === (x.neutral ? "n" : "b")) || (x.home === st.a && x.away === st.b && st.site === (x.neutral ? "n" : "a"))));
function forecast(st, games) {
  const r = predict(st.a, st.b, st.site, st.po), x = onSchedule(games, st), s = x && x.home === st.a ? "home" : "away", o = s === "home" ? "away" : "home";
  return x ? { ...r, p: s === "home" ? x.p_home : 1 - x.p_home, mu: s === "home" ? x.margin : -x.margin, ptsA: x[`pts_${s}`], ptsB: x[`pts_${o}`] } : { ...r, mu: r.margin, ptsA: (r.total + r.margin) / 2, ptsB: (r.total - r.margin) / 2 };
}

async function viewMatchup(args, params) {
  const [games] = await Promise.all([get("games.json", true), loadModel()]);
  const names = RATINGS.teams.map((t) => t.team), of = (k) => (TEAMS[params.get(k)] ? params.get(k) : null);   // best first
  const st = { a: of("a") || names.find((n) => n !== of("b")), site: ["a", "b", "n"].includes(params.get("site")) ? params.get("site") : "b", po: params.get("po") === "1" ? 1 : 0 };
  st.b = of("b") && of("b") !== st.a ? of("b") : names.find((n) => n !== st.a);
  const html = () => {
    const a = TEAMS[st.a], b = TEAMS[st.b], r = forecast(st, games), home = st.site === "n" ? "" : st.site;
    const side = (t, p, pts) => ({ t, name: t.team, num: Math.round(pts), p });
    // 32 teams fit the phone's own list; 260 need the search box
    const menu = (k) => (CFB ? `<button class="tap ${k}" data-team="${k}" aria-label="${k === "a" ? "First" : "Second"} team: ${esc(st[k])}. Change it."></button>`
      : `<select class="tap ${k}" data-set="${k}" aria-label="${k === "a" ? "First" : "Second"} team">${names.slice().sort().map((n) => `<option${n === st[k] ? " selected" : ""}>${esc(n)}</option>`).join("")}</select>`);
    return `<h1 class="sr">Matchups</h1><div style="${css(trailVars(a, b, home))}"><div class="open late">
      <div><div><div class="hold">${versus(side(a, r.p, r.ptsA), side(b, 1 - r.p, r.ptsB), { home, menus: true })}${menu("a")}${menu("b")}</div>
      <div class="line"><b>${favored(a, b, r.mu)}</b><span>${pick("site", [["b", `At ${st.b}`, `At ${short(b)}`], ["a", `At ${st.a}`, `At ${short(a)}`], ["n", "Neutral site", "Neutral"]], st.site, "Where they play")}${pick("po", [["0", "Regular season"], ["1", CFB ? "Postseason" : "Playoffs"]], String(st.po), "Kind of game")}</span></div></div>
        <section class="sec first"><h2>This season</h2>${seasonTape(a, b)}</section></div>
      <div><div class="turf" style="${css(gameVars(a, b, home))}">${gridiron(60 - 50 * clamp1(r.mu / 14), { name: a.team, src: logoUrl(a) }, { name: b.team, src: logoUrl(b) })}</div>
        <div class="strips turf">${forecastStrips(a, b, r)}</div>
        <section class="sec"><h2>On the field</h2><div class="strips turf">${fieldStrips(a, b)}</div></section></div></div></div>`;
  };
  const moved = () => { keep({ ...st, po: st.po === 1 }); return "roll"; };
  // picking the other side's team trades places
  const team = (k) => (n) => {
    if (st[k === "a" ? "b" : "a"] === n) { [st.a, st.b] = [st.b, st.a]; if (st.site !== "n") st.site = st.site === "a" ? "b" : "a"; } else st[k] = n;
    return moved();
  };
  const page = { title: "Matchups", html, set: { a: team("a"), b: team("b"), site(v) { st.site = v; return moved(); }, po(v) { st.po = Number(v); return moved(); } } };
  const ask = (e) => { const x = e.target.closest("[data-team]"); if (x) find((n) => { page.set[x.dataset.team](n); redraw("roll"); }); };
  app.addEventListener("click", ask);
  page.leave = () => app.removeEventListener("click", ask);
  return page;
}

// ---------------------------------------------------------------- the panel beside the list of games on a wide screen
function gamePanel(g) {
  const side = (k) => ({ t: g[k].t, name: g[k].name, num: g[k].pts, p: k === "a" ? g.p : 1 - g.p, has: g[k].has }), x = g.raw;
  const f = g.pre >= 0.5 ? g.a : g.b, before = `${esc(short(f.t))} ${isNum(g.m) ? spread(g.m) : ""}, ${whole(Math.max(g.pre, 1 - g.pre))}% before the game`;
  const known = MODEL && g.state === "pre" && TEAMS[g.a.name] && TEAMS[g.b.name];
  const strips = known ? `<div class="turf" style="${css(gameVars(g.a.t, g.b.t, g.home))}">${gridiron(60 - 50 * clamp1(g.m / 14), { name: g.a.name, src: logoUrl(g.a.t) }, { name: g.b.name, src: logoUrl(g.b.t) })}</div><div class="strips turf">${forecastStrips(g.a.t, g.b.t, predict(g.a.name, g.b.name, g.home ? "b" : "n", x.stype === 3 ? 1 : 0))}</div>` : "";
  return `<div style="${css(trailVars(g.a.t, g.b.t, g.home))}">${versus(side("a"), side("b"), { home: g.home, state: g.state })}
    <div class="line"><b>${g.state === "pre" ? favored(g.a.t, g.b.t, g.m) : g.state === "in" ? esc(g.clock) : "Final"}</b><span>${g.state !== "pre" ? before : g.home ? `at ${esc(g.b.name)}` : esc(x.city || "Neutral site")}</span></div>${strips}</div>`;
}

export { viewMatchup, gamePanel };
