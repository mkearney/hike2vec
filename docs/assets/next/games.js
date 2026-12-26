// Games: a week of games with our forecasts next to the betting lines, live scores, and results.

import { esc, isNum, fmt, pct, ord, inTZ, timeFmt } from "../js/util.js";
import { CFB, href } from "../js/league.js";
import { get, wxText, wxNotable, TEAMS, RATINGS, pollRank, liveOK, labHref, inConf } from "../js/data.js";
import { qName, liveModel } from "../js/live.js";
import { SB, boardWP, sbTick } from "../js/scoreboard.js";
import { loadModel } from "../js/model.js";
import { board } from "./board.js";
import { pick, spread, whole } from "./parts.js";
import { wide } from "./shell.js";
import { gamePanel } from "./matchup.js";

// ---------------------------------------------------------------- one game, in the shape the lists use
const between = (b) => /HALFTIME|END_PERIOD/.test(b.name || "");
// the clock as briefly as it reads: "3rd 4:12", "Half", "End 3rd". College overtime has no clock.
const clockOf = (b) => (/HALFTIME/.test(b.name || "") ? "Half" : between(b) ? `End ${qName(b.q)}` : CFB && b.q >= 5 ? qName(b.q) : `${qName(b.q)} ${b.disp || ""}`);
// last name only, with a suffix that belongs to it ("Marvin Harrison Jr." reads "Harrison Jr.")
const lastName = (n) => { const w = String(n || "").trim().split(/\s+/); return w.slice(w.length > 2 && /^(jr|sr|ii|iii|iv|v)\.?$/i.test(w[w.length - 1]) ? -2 : -1).join(" "); };
const bowl = (note) => note.replace(/ (?:Presented|Pres\.) by.*/i, "").replace("College Football Playoff", "CFP");
// a line about the game: its bowl, a neutral city, weather that matters, a quarterback who might not start, a team with
// nothing left to play for, and the down and distance while it's on
function tagOf(x, state, sb) {
  const out = [x.note && bowl(x.note), x.neutral && x.city], sit = state === "in" && !between(sb) ? sb.sit : null;
  if (state === "pre") {
    if (wxNotable(x.wx)) out.push(wxText(x.wx));
    for (const k of ["away", "home"]) {
      if (isNum(x[`qb_${k}_p`])) out.push(`${lastName(x[`qb_${k}`])} ${pct(x[`qb_${k}_p`])} to start`);
      if (isNum(x[`settled_${k}`])) out.push(`${x[k]} locked into the ${ord(x[`settled_${k}`])} seed`);
    }
  }
  if (sit && sit.dd && sit.spot) out.push(`${sit.dd} at ${sit.spot}`);
  return out.filter(Boolean).join(", ");
}
// x is a record of games.json. A game that's on, or just over, takes its score from the scoreboard.
function toGame(x) {
  const sb = liveOK(x) ? SB.map.get(String(x.id)) : null, done = isNum(x.home_pts);
  const state = done || (sb && sb.state === "post") ? "post" : sb && sb.state === "in" ? "in" : "pre";
  const w = state === "in" ? boardWP(sb, x) : null;   // the home team's chance now
  const g = { id: String(x.id), start: x.date, state, home: x.neutral ? "" : "b", raw: x, p: 1 - (isNum(w) ? w : x.p_home), pre: 1 - x.p_home, m: isNum(x.margin) ? -x.margin : null, tag: tagOf(x, state, sb) };
  const side = (k) => {
    const pts = done ? x[`${k}_pts`] : state === "pre" ? x[`pts_${k}`] : sb[k].score;
    return { t: TEAMS[x[k]] || { team: x[k], rank: 999 }, name: x[k], rank: pollRank(x[k]), note: esc(lastName(x[`qb_${k}`])), pts: isNum(pts) ? Math.round(pts) : "",
      has: state === "in" && !between(sb) && !!sb.sit && sb.sit.poss === sb[k].id };
  };
  g.a = side("away"); g.b = side("home");
  if (state === "post") g.won = g.a.pts > g.b.pts ? "a" : g.b.pts > g.a.pts ? "b" : "";
  if (state === "in") g.clock = clockOf(sb);
  // our spread and the betting line, each beside the team it favors. A live game's clock sits where they were.
  const fav = g.pre >= 0.5 ? "a" : "b", lined = x.line > 0 ? "a" : "b";   // the line is the home team's: −3 means it gives three points
  for (const k of ["a", "b"]) g[k].cells = [g[k].pts, ...(state === "in" ? [`<span class="clock">${k === "a" ? esc(g.clock) : ""}</span>`] : [fav === k ? spread(g.m) : "", isNum(x.line) && lined === k ? spread(x.line) : ""])];
  g.href = state !== "pre" && liveOK(x) ? href("game", g.id) : TEAMS[x.away] && TEAMS[x.home] ? labHref(x.away, x.home, x.neutral ? "n" : "b", x.stype === 3) : "";
  return g;
}

// ---------------------------------------------------------------- the page
// college picks: a level or a conference, and only the games with a ranked team. They stick between visits.
const KEY = "hike2vec-games-cfb", S = { conf: CFB ? "FBS" : "", ranked: CFB, week: "" };
if (CFB) try { const v = JSON.parse(localStorage.getItem(KEY) || "{}"); if (typeof v.conf === "string") S.conf = v.conf; if (typeof v.ranked === "boolean") S.ranked = v.ranked; } catch (e) { /* storage blocked */ }
const save = () => { try { localStorage.setItem(KEY, JSON.stringify({ conf: S.conf, ranked: S.ranked })); } catch (e) { /* ignore */ } };
// "Sun 1:00 PM", with the date once it's more than a few days away
const kickoff = (iso) => { const d = new Date(iso), far = d - Date.now() > 6 * 864e5; return isNaN(d) ? "Time not set" : `${inTZ(d, far ? { weekday: "short", month: "short", day: "numeric" } : { weekday: "short" }, "toLocaleDateString")} ${inTZ(d, { hour: "numeric", minute: "2-digit" })}`; };
const at = (x) => { const t = Date.parse(x.date); return isNaN(t) ? Infinity : t; };
const short = (x) => esc(x.t.abbr || x.name);

async function viewGames() {
  const [d] = await Promise.all([get("games.json"), liveModel(), wide.matches ? loadModel().catch(() => {}) : null]);
  const done = new Set(d.results.map((x) => String(x.id))), byWeek = new Map();
  for (const x of [...d.results, ...d.upcoming.filter((x) => !done.has(String(x.id)))]) { if (!byWeek.has(x.label)) byWeek.set(x.label, []); byWeek.get(x.label).push(x); }
  const weeks = [...byWeek.keys()], ahead = weeks.findIndex((w) => byWeek.get(w).some((x) => !isNum(x.home_pts)));   // the first week with a game left
  const now = weeks[ahead < 0 ? weeks.length - 1 : ahead] || "";
  if (!weeks.includes(S.week)) S.week = now;
  const team = (n) => TEAMS[n] || {}, ranked = (x) => !!pollRank(x.home) || !!pollRank(x.away);
  const keep = (x) => !CFB || ((!S.conf || inConf(team(x.home), S.conf) || inConf(team(x.away), S.conf)) && (!S.ranked || ranked(x)));
  const confs = (lvl) => [...new Set(RATINGS.teams.filter((t) => t.conf === lvl).map((t) => t.div))].filter(Boolean).sort().map((c) => [`${lvl}:${c}`, c]);
  const page = board(() => {
    const all = byWeek.get(S.week) || [], before = weeks[weeks.indexOf(S.week) - 1], acc = d.summary || {};
    const games = all.filter(keep).map(toGame).sort((x, y) => at(x.raw) - at(y.raw) || x.a.t.rank + x.b.t.rank - y.a.t.rank - y.b.t.rank);
    return {
      title: "Games", periods: weeks.map((w) => ({ key: w, label: w.replace(" and playoff", ""), games: w === S.week ? games : [] })), cur: S.week, pick: (v) => { S.week = v; },
      columns: ["Proj", "Model", "Line", "Win %"], group: (g) => kickoff(g.start),
      line: (g) => { const f = g.m > 0 ? g.a : g.b, line = g.raw.line; return g.state === "in" ? [esc(g.clock), `${short(g.pre >= 0.5 ? g.a : g.b)} ${whole(Math.max(g.pre, 1 - g.pre))}% at kickoff`]
        : [`${inTZ(new Date(g.start), { weekday: "short" }, "toLocaleDateString")} ${timeFmt(g.start)}`, `${Math.abs(g.m) < 0.05 ? "Even" : `${short(f)} ${spread(g.m)}`}${isNum(line) ? `, line ${(line > 0) === (g.m > 0) || !line ? "" : `${short(line > 0 ? g.a : g.b)} `}${spread(line)}` : ""}`]; },
      filters: CFB ? pick("show", [["1", "Ranked teams"], ["0", "All games"]], S.ranked ? "1" : "0", "Which games")
        + pick("conf", [["", "All of college"], ["FBS", "FBS"], ["FCS", "FCS"], { label: "FBS conferences", opts: confs("FBS") }, { label: "FCS conferences", opts: confs("FCS") }], S.conf, "Level or conference") : "",
      // a conference or the FCS means all its games: the polls only rank FBS teams
      set: { show(v) { S.ranked = v === "1"; save(); }, conf(v) { S.conf = v; if (v && v !== "FBS") S.ranked = false; save(); } },
      earlier: before && S.week === now ? { key: before, label: `${before} results` } : null,
      foot: acc.n ? `<b>${Math.round(100 * acc.accuracy)} percent</b> of winners picked in ${acc.n.toLocaleString()} games this season. The average miss is ${fmt(acc.mae)} points.` : "",
      empty: `<p class="none">${all.length ? `No games for these picks. <button class="link" data-set="show" data-v="0">Show all ${all.length}</button>` : "No games scheduled."}</p>`,
      peek: gamePanel,
    };
  });
  SB.subs.add(page.news);
  if (Date.now() - SB.at > 25000) sbTick();
  page.leave = () => { SB.subs.delete(page.news); page.off(); };
  return page;
}

export { viewGames, toGame, lastName };
