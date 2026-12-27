// Matchups: any two teams, anywhere, with what moves the forecast.

import { esc, isNum, fmt, sgn, pct, ord } from "./util.js";
import { CFB, app } from "./league.js";
import { get, teams, rec, TEAMS, RATINGS } from "./data.js";
import { MODEL, loadModel, predict } from "./model.js";
import { field, gridiron } from "./field.js";
import { logoUrl, trailVars, gameVars, css } from "./colors.js";
import { versus, pick, strip, tape, spread, worth, tenths } from "./parts.js";
import { redraw, find, keep } from "./shell.js";

const clamp1 = (v) => Math.max(-1, Math.min(1, v));
const short = (t) => t.abbr || t.team;
const favored = (a, b, m) => (Math.abs(m) < 0.05 ? "Even" : `${esc(short(m > 0 ? a : b))} ${spread(m)}`);

// ---------------------------------------------------------------- the strips
// Each row is a field with a goalpost at both ends. The ball sits nearer the team the row favors, whose name is at the end
// of the line, with how many points the part is worth when it's a part of the forecast.
const drive = (label, f, who, tip) => strip(label, field(60, 60 - f * 46, f > 0.04 ? "a" : f < -0.04 ? "b" : ""), who, tip);
// each part of the forecast: a shorter name for it, and what it is
const PARTS = { "Team strength": ["Strength", "Ratings from every game this season"], Quarterbacks: ["QBs", CFB ? "How good each starter is, and how unproven" : "How good each starter is"],
  "Rest and travel": ["Rest, travel", CFB ? "Days off, travel, and the weather" : "Days off, travel, and teams that might rest their starters"], "Home field": ["Home", "Playing at home"], "Recruiting talent": ["Talent", "How highly the players were rated as recruits"],
  Experience: ["Experience", "Past seasons’ yards from players who have played this season"], "Roster value": ["Roster", "What a team pays its best-paid healthy players, quarterbacks aside"], "Matchup network": ["Matchup", "How the neural network’s read of these two teams moves the line"] };
const why = (label) => `${PARTS[label][1]}, in points.`;
// The model here makes both teams' weeks the same: no extra days off, no bad weather, and starters who are sure to play. The
// forecast of a game on the schedule (x) knows better, so what it has on top of this one goes to the part it's about, and
// the parts add up to the spread we list.
function listed(r, margin, x) {
  const to = isNum(x.qb_home_p) || isNum(x.qb_away_p) ? "Quarterbacks" : "Rest and travel";
  return isNum(margin) ? { ...r, margin, grp: r.grp.map(([label, v]) => [label, label === to ? v + margin - r.margin : v]) } : r;
}
// the parts as we show them: [name, points for a]
const partsOf = (r) => { const v = tenths(r.grp.map((x) => x[1]), r.margin); return r.grp.map(([label], i) => [label, v[i]]); };
const forecastStrips = (a, b, r) => partsOf(r).map(([label, v]) => drive(label === "Matchup network" ? "Matchup" : label, Math.abs(v) < 0.3 ? 0 : clamp1(v / 8), worth(a, b, v), why(label))).join("");
// offense against defense on one stat, both ends of the field counted
const ENDS = [["Scoring", "off", "def"], ["Passing", "pass_o", "pass_d"], ["Running", "rush_o", "rush_d"], ["Play success", "sr_o", "sr_d", "Share of plays that gain enough yards to stay on schedule. "]];
function fieldStrips(a, b) {
  const all = RATINGS.teams, rank = (k, v, s) => 1 + all.filter((t) => isNum(t[k]) && s * (t[k] - v) > 0).length;
  // z-scores, not percentiles, so two top teams still pull apart. Lower is better for a defense.
  const z = (k, v) => { const xs = all.map((t) => t[k]).filter(isNum), m = xs.reduce((s, x) => s + x, 0) / xs.length; return (v - m) / (Math.sqrt(xs.reduce((s, x) => s + (x - m) ** 2, 0) / xs.length) || 1); };
  return ENDS.map(([label, ko, kd, why = ""]) => {
    const edge = (o, d) => z(ko, o[ko]) + z(kd, d[kd]), f = (edge(a, b) - edge(b, a)) / 3;   // the offense's quality plus how much the defense gives up
    const line = (o, d) => `${o.team} offense ${ord(rank(ko, o[ko], 1))}, ${d.team} defense ${ord(rank(kd, d[kd], -1))}`;
    const even = Math.abs(f) < 0.06;
    return drive(label, even ? 0 : clamp1(f), even ? "Even" : esc(short(f > 0 ? a : b)), `${why}${line(a, b)}. ${line(b, a)}. Ranks of ${all.length}.`);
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
    ...SEASON.filter(([, k]) => isNum(a[k]) && isNum(b[k])).map(([label, k, d, s, tip]) => { const f = (v) => (d === "%" ? pct(v) : d === 2 || k === "sos" ? sgn(v, d) : fmt(v, d)); return [label, f(a[k]), f(b[k]), better(s * (a[k] - b[k])), tip]; })], a, b);
}

// ---------------------------------------------------------------- the page
// the game on the schedule between these two at this site, if there is one, so this page and Games show the same forecast
const onSchedule = (games, st) => (games ? games.upcoming : []).find((x) => (x.stype === 3 ? 1 : 0) === st.po
  && ((x.away === st.a && x.home === st.b && st.site === (x.neutral ? "n" : "b")) || (x.home === st.a && x.away === st.b && st.site === (x.neutral ? "n" : "a"))));
function forecast(st, games) {
  const r = predict(st.a, st.b, st.site, st.po), x = onSchedule(games, st), s = x && x.home === st.a ? "home" : "away", o = s === "home" ? "away" : "home";
  const mu = x && (s === "home" ? x.margin : -x.margin);
  return x ? { ...listed(r, mu, x), p: s === "home" ? x.p_home : 1 - x.p_home, mu, ptsA: x[`pts_${s}`], ptsB: x[`pts_${o}`] } : { ...r, mu: r.margin, ptsA: (r.total + r.margin) / 2, ptsB: (r.total - r.margin) / 2 };
}

async function viewMatchup(args, params) {
  const [games] = await Promise.all([get("games.json", true), loadModel(), teams()]);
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

// the same parts for a game in a list, on a wide screen. Ratings move after a game, so one that's over has none.
const gameParts = (g) => (MODEL && g.state !== "post" && TEAMS[g.a.name] && TEAMS[g.b.name]
  ? partsOf(listed(predict(g.a.name, g.b.name, g.home ? "b" : "n", g.raw.stype === 3 ? 1 : 0), g.spreads[0], g.raw)).map(([label, v]) => [PARTS[label][0], why(label), v]) : null);

export { viewMatchup, gameParts };
