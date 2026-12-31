// A game's own page for football: what its parts say. gamepage.js draws them.

import { esc, isNum, fmt, sgn, pct, ord, clamp, inTZ, timeFmt } from "./util.js";
import { CFB } from "./league.js";
import { get, teams, wxText, TEAMS, labHref } from "./data.js";
import { FEED, LIVE, liveModel, qName, toCap, cleanText, readGame, liveStats } from "./live.js";
import { TOSS_UP, fourths } from "./fourth.js";
import { logo, logoUrl, gameVars, css } from "./colors.js";
import { gridiron } from "./field.js";
import { say, spread, curly } from "./parts.js";
import { wide } from "./shell.js";
import { gamePage } from "./gamepage.js";

// What happened on a play. The stats crews write for each other, so this drops what a fan can't use (formations, jersey
// numbers, snappers and holders, the clock, reviews) and spells out what's left.
const low = (s) => s.toLowerCase(), PLAIN = [
  [/\s*(?:\*\* Injury Update|The previous play is under).*$/i, ""], [/^.*the play was REVERSED\.\s*(?:\([^)]*\)\s*)*(?=\S)/, ""], [/\.(?=(?:PENALTY|[A-Z][a-z]{2,}) )/g, ". "], [/ \[([^\]]+)\]/g, ", QB hit by $1"], [/[A-Z]\.[\w'-]+ reported in as eligible\.\s*/g, ""], [/^(?:No Huddle\b[-, ]*)?(?:Shotgun\b[-, ]*)?/i, ""], [/#\d+ (?=[A-Z])/g, ""],
  [/, Center-[^,]+?(?=,|\.?$)/g, ""], [/, Holder-[^,]+?(?=,|\.?$)/g, ""], [/ \(H: [^)]*\)/g, ""], [/ TOUCHDOWN,? clock \d+:\d+ (?=\S)/g, ", touchdown. "], [/,? (?:clock \d+:\d+|End Of Play)\b/gi, ""],
  [/\b1ST DOWN\b/g, "first down"], [/(^|[. ]+)PENALTY (on )?/g, (m, a, on) => `${a ? ". " : ""}Penalty${on ? " on " : ", "}`], [/ - No Play/g, ", no play"],
  [/\b(?:INTERCEPTED|TOUCHDOWN|FUMBLED?S?|RECOVERED|SAFETY|BLOCKED|MUFFS|REVERSED|NULLIFIED|GOOD|No Good|Wide Left|Wide Right|NO PLAY|TURNOVER ON DOWNS|TWO-POINT CONVERSION ATTEMPT|DEFENSIVE TWO-POINT ATTEMPT|ATTEMPT (?:SUCCEEDS|FAILS)|END (?:QUARTER|GAME|OF))\b/g, low],
  [/ (?:caught at|thrown to) (?:the )?[A-Z]+\d\d,?/g, ""], [/ (broken up by|QB hurried)/g, ", $1"], [/ for (?:a )?(?:loss of )?-?(\d+) yards?(?= loss\b)|(?<= for) (?:a )?loss of (\d+) yards?/g, (m, a, b) => (a ? ` for a loss of ${a}` : ` a loss of ${b}`)], [/ loss of (\d+) loss\b/g, " loss of $1"],
  [/ for -(\d+) yards?/g, " for a loss of $1"], [/ for 0 yards\b/g, " for no gain"], [/(\d yards?) gain\b/g, "$1"], [/\b(pushed|ran) ob\b/g, "$1 out of bounds"], [/\b(?:the )?[A-Z]{2,5}00\b/g, "the end zone"], [/\b([A-Z]{2,5})0?(\d+)\b/g, "$1 $2"],
  [/\b([A-Z])\.(?=[A-Z][a-z'’])/g, "$1. "], [/\s{2,}/g, " "], [/ zone touchdown/g, " zone, touchdown"], [/(?<=\d|zone) (?=[A-Z]\. [A-Z][\w'. -]+? return \d)/g, ", "], [/(?<![.,]) (?=[A-Z]\. [A-Z][\w'. -]+? kick attempt)/g, ". "],
  [/(^|(?<!\b(?:[JS]r|[A-Z]))[.!?] )([a-z])/g, (m, a, b) => a + b.toUpperCase()]];
const told = (p) => PLAIN.reduce((s, [was, now]) => s.replace(was, now), cleanText(p.text)).trim() || p.ttext;
const phase = (G) => (G.status.type || {}).name || "";
function status(G) {
  if (G.state === "pre") return `${inTZ(new Date(G.date), { weekday: "short", month: "short", day: "numeric" })}, ${timeFmt(G.date)}`;
  if (G.state === "post") return G.q >= 5 ? "Final, overtime" : "Final";
  if (/HALFTIME/.test(phase(G))) return "Halftime";
  if (/END_PERIOD/.test(phase(G))) return `End of ${G.q >= 5 ? qName(G.q) : `the ${ord(G.q)}`}`;
  return G.q >= 5 ? `${qName(G.q)}${CFB ? "" : `, ${G.status.displayClock || ""}`}` : `${ord(G.q)} quarter, ${G.status.displayClock || ""}`;
}

// ---------------------------------------------------------------- where the ball is
const downs = (s) => `${ord(s.down)} & ${s.togo >= s.yl ? "Goal" : s.togo}`;
// yl counts the yards left to the other team's end zone: over 50 is still the offense's own side
const spot = (G, s) => { const them = s.team === G.home.id ? G.away : G.home; return s.yl === 50 ? "midfield" : s.yl > 50 ? `${G.T[s.team].abbr} ${100 - s.yl}` : `${them.abbr} ${s.yl}`; };
// the next play's down and spot, or nothing when the last play's don't carry over: at halftime, and after the fourth quarter
function next(G) {
  const last = G.plays[G.plays.length - 1], s = last && last.e, over = /HALFTIME/.test(phase(G)) || (/END_PERIOD/.test(phase(G)) && G.q >= 4);
  return G.state === "in" && !over && s && s.down >= 1 && s.down <= 4 && s.yl >= 1 && G.T[s.team] ? s : null;
}
const aside = (G) => { const s = next(G); return s ? esc(`${downs(s)} at ${spot(G, s)}`) : ""; };
// The field, with the ball where the forecast has it before the game, and where it really is during one. The visitors
// defend the end zone on the left.
function scene(G) {
  const s = next(G);
  if (!s && !(G.state === "pre" && G.pg)) return "";
  const way = s && s.team === G.home.id ? -1 : 1, goal = way > 0 ? 110 : 10, X = s ? goal - way * s.yl : 60 + 50 * clamp(G.pg.margin / 14, -1, 1), side = (t) => ({ name: t.nick, src: logoUrl(t) });
  return `<div class="turf" style="${css(gameVars(G.away, G.home, G.neutral ? "" : "b"))}">${gridiron(X, side(G.away), side(G.home), s && s.togo < s.yl ? X + way * s.togo : null)}</div>`;
}
// timeouts left, as three marks after the name
function timeouts(G, t) {
  if (G.state !== "in" || !isNum(t.used) || (CFB && G.q >= 5)) return "";
  const left = clamp(toCap(G.q) - t.used, 0, 3);
  return `<span class="outs" role="img" aria-label="${left} timeout${left === 1 ? "" : "s"} left">${[0, 1, 2].map((k) => `<i${k < left ? ` class="on"` : ""}></i>`).join("")}</span>`;
}

// ---------------------------------------------------------------- the chart
function plan(G) {
  const extra = Math.max(0, G.q - 4, ...G.points.map((p) => (p.t > 3600 ? Math.ceil((p.t - 3600) / G.otLen) : 0))), ot = Array.from({ length: extra }, (_, k) => k);
  return { total: 3600 + extra * G.otLen, marks: [900, 1800, 2700, ...ot.map((k) => 3600 + k * G.otLen)], dots: G.points.filter((p) => p.score),
    labels: [...[0, 1, 2, 3].map((k) => [(k + 0.5) * 900, ord(k + 1)]), ...ot.map((k) => [3600 + (k + 0.5) * G.otLen, qName(k + 5)])] };
}
const about = (G, p) => ({ hs: p.play ? p.play.hs1 : 0, as: p.play ? p.play.as1 : 0, when: p.end ? "Final" : p.play ? `${qName(p.play.q)} ${p.play.clk || ""}` : "Kickoff", text: p.play && !p.end ? told(p.play) : "" });

// the five biggest changes, in game order
const swings = (G) => (LIVE ? G.plays.filter((p) => isNum(p.dwp)).sort((a, b) => Math.abs(b.dwp) - Math.abs(a.dwp)).slice(0, 5).sort((a, b) => G.plays.indexOf(a) - G.plays.indexOf(b)) : [])
  .map((p) => ({ d: p.dwp, when: `${qName(p.q)} ${esc(p.clk || "")}${p.valid ? `, ${downs(p.s)}` : ""}, ${esc(G.away.abbr)} ${p.as1}, ${esc(G.home.abbr)} ${p.hs1}`, text: esc(told(p)) }));

// ---------------------------------------------------------------- the numbers and the players
const stats = (G) => (G.stats ||= liveStats(G));
const per = (sum, n) => (t) => (t[n] ? t[sum] / t[n] : null), E = "Expected points added";
const NUMBERS = [["EPA per play", per("epa", "n"), (v) => sgn(v, 2), 1, `${E} per pass or run. Higher is better for the offense.`], ["Success rate", per("succ", "n"), pct, 1, "Share of plays that added expected points"],
  ["EPA per dropback", per("dbE", "db"), (v) => sgn(v, 2), 1, `${E} per pass, sack, or scramble`], ["EPA per run", per("ruE", "ru"), (v) => sgn(v, 2), 1, `${E} per designed run`],
  ["Yards per play", per("yds", "n"), (v) => fmt(v, 1), 1, "Passes and runs"], ["Explosive plays", (t) => t.expl, String, 1, "Passes of 20 yards or more and runs of 10 or more"], ["Turnovers", (t) => t.to, String, -1, "Interceptions and lost fumbles"],
  ["Plays", (t) => t.n, String, 0, "Passes and runs, without kneel-downs and spikes"]];
function numbers(G) {
  const { tm } = stats(G), a = tm[G.away.id], h = tm[G.home.id];
  if (!a.n && !h.n) return null;
  return NUMBERS.map(([label, f, show, good, tip]) => { const x = f(a), y = f(h), d = isNum(x) && isNum(y) ? good * (x - y) : 0; return [label, isNum(x) ? show(x) : "–", isNum(y) ? show(y) : "–", d > 0 ? "a" : d < 0 ? "b" : "", tip]; });
}
const ROLES = [["db", "dropback"], ["ru", "run"], ["tg", "target"]];
function players(G) {
  const all = stats(G).players.filter((p) => p.db + p.ru + p.tg >= 3).sort((a, b) => b.epa - a.epa), xs = all.length > 10 ? [...all.slice(0, 7), ...all.slice(-3)] : all;   // the best, then the worst
  if (!xs.length) return "";
  const role = (p) => ROLES.filter(([k]) => p[k]).sort((a, b) => p[b[0]] - p[a[0]]).map(([k, l]) => `${p[k]} ${l}${p[k] === 1 ? "" : "s"}`).join(", ");
  return `<table class="tbl plain box"><thead><tr><th class="l"><span class="sr">Player</span></th><th class="on"${say(`${E} on the player’s dropbacks, runs, and targets. A completion counts for the passer and the receiver.`)}><span>EPA</span></th></tr></thead><tbody>${xs.map((p) => `<tr>
    <td class="l"><span class="who">${logo(G.T[p.team])}<span class="id"><span class="nm">${esc(curly(p.name))}</span><small>${role(p)}</small></span></span></td><td class="main">${sgn(Math.round(10 * p.epa) / 10, 1)}</td></tr>`).join("")}</tbody></table>`;
}

// Every 4th down, newest first: what the team did, its chance to win with each choice, and what the numbers liked best
const DID = { go: "went for it", fg: "tried a field goal", punt: "punted" }, CHOICE = { go: "Go for it", fg: "field goal", punt: "punt" };
function calls(G) {
  const xs = LIVE ? fourths(G) : [], at = next(G);
  const row = (x) => {
    const s = x.p ? x.p.s : at, best = Object.keys(CHOICE).filter((k) => isNum(x[k])).map((k) => `${CHOICE[k]} ${pct(x[k])}`).join(", ");
    // the gap between the numbers as they're shown, so a reader who subtracts gets the same one
    const gap = Math.round(100 * x.go) - Math.round(100 * (x.go - x.boost));
    return s ? `<li><div><small>${x.p ? `${qName(x.p.q)} ${esc(x.p.clk || "")}` : "Now"}, ${esc(`${downs(s)} at ${spot(G, s)}`)}</small><p>${esc(G.T[s.team].abbr)} ${x.p ? DID[x.did] : "has the ball"}. ${best}.</p></div><b>${Math.abs(gap) < 100 * TOSS_UP ? "Toss-up" : `${gap > 0 ? "Go" : "Kick"} +${Math.abs(gap)}%`}</b></li>` : "";
  };
  return xs.map(row).join("");
}
const fourthDowns = (G, cls = "swings") => { const list = calls(G); return list ? `<section class="sec"><div class="hd"><h2>4th downs</h2><span${say("The team’s chance to win with each choice. A gap under 2 points is a toss-up.")}>Chance to win</span></div><ol class="${cls}">${list}</ol></section>` : ""; };
// On a phone they follow the players. gamepage.js, which both sites share, closes the players' section after this. On a
// computer they go across the bottom, in two columns.
function playersAndCalls(G) {
  const who = players(G), more = who && !wide.matches ? fourthDowns(G) : "";
  return more ? `${who}</section>${more.replace(/<\/section>$/, "")}` : who;
}
const under = (G) => (players(G) ? fourthDowns(G, "swings long") : "");

// ---------------------------------------------------------------- every drive, newest first
function folds(G) {
  const now = G.state === "in" && G.drives.length ? G.drives[G.drives.length - 1] : null;
  return G.drives.map((d) => {
    const t = G.T[d.team], own = (v) => (isNum(v) && t ? (t.side === "home" ? v : -v) : null), rated = d.plays.filter((p) => p.kind !== "other" && isNum(p.dwp)), going = d === now && !d.result;   // the feed names the result as soon as a drive ends
    return { key: `d${d.id}`, title: going ? "In progress" : d.result || "Drive", sub: [d.desc.replace(/-(?=\d)/g, "−"), d.q ? `${qName(d.q)} ${d.clk || ""}` : ""].filter(Boolean).join(", "), team: d.team, d: rated.length ? own(rated.reduce((s, p) => s + p.dwp, 0)) : null, now: going,
      rows: () => d.plays.map((p) => ({ clk: p.clk || "", text: told(p), note: p.kind !== "other" && p.valid ? downs(p.s) : "", quiet: p.kind === "other", score: isNum(p.epa) ? sgn(p.epa, 1) : "", scored: p.hs1 !== p.hs0 || p.as1 !== p.as0, d: own(p.dwp), big: isNum(p.dwp) && Math.abs(p.dwp) >= 0.08 })) };
  }).reverse();
}

async function viewGame([id]) {
  const [games] = await Promise.all([get("games.json", true), liveModel(), teams()]);
  const pg = games ? [...games.upcoming, ...games.results].find((g) => String(g.id) === String(id)) || null : null;
  const load = async () => {
    const r = await fetch(`${FEED}/summary?event=${encodeURIComponent(id)}`);
    if (!r.ok) throw new Error(`HTTP ${r.status}`);
    return readGame(await r.json(), pg);
  };
  return gamePage({
    load, status, aside, plan, about, swings, numbers, players: playersAndCalls, under, folds, beside: timeouts, scene, plays: "Drives", rowHead: ["EPA", "Win %"], periods: ["1", "2", "3", "4"],
    has: (G) => (/HALFTIME|END_PERIOD/.test(phase(G)) ? null : (Object.values(G.T).find((t) => t.poss) || {}).id),
    before: () => ({ a: pg && isNum(pg.pts_away) ? Math.round(pg.pts_away) : "", b: pg && isNum(pg.pts_home) ? Math.round(pg.pts_home) : "" }),
    forecast(G) {
      if (!pg) return null;
      const home = pg.p_home >= 0.5, href = TEAMS[pg.home] && TEAMS[pg.away] ? labHref(pg.away, pg.home, G.neutral ? "n" : "b", G.stype === 3) : "";
      return { text: `${esc((home ? G.home : G.away).abbr)} ${spread(pg.margin)}, ${pct(Math.max(pg.p_home, 1 - pg.p_home))}`, href };
    },
    soon: (G) => [...(pg && pg.qb_away && pg.qb_home ? [["Quarterback", esc(pg.qb_away), esc(pg.qb_home), "", "Expected starters"]] : []), ["Record", ...[G.away, G.home].map((t) => esc((t.record || "").replace(/-/g, "–")) || "–"), ""]],
    where: (G) => [G.venue, pg && pg.wx ? wxText(pg.wx) : ""].filter(Boolean).join(", "),
    title: (G) => (G.state === "pre" ? `${G.away.abbr} at ${G.home.abbr}` : `${G.state === "in" ? "● " : ""}${G.away.abbr} ${G.away.score}, ${G.home.abbr} ${G.home.score} · ${G.state === "post" ? "Final" : `${qName(G.q)} ${G.status.displayClock || ""}`}`),
  });
}

export { viewGame };
