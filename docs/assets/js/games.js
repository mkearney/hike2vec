// Games: a week of games with our forecasts next to the betting lines, live scores, and results.

import { esc, isNum, ord, inTZ } from "./util.js";
import { CFB, href } from "./league.js";
import { get, teams, wxText, wxNotable, TEAMS, RATINGS, pollRank, liveOK, labHref, inConf } from "./data.js";
import { qName } from "./live.js";
import { SB, boardWP, sbTick } from "./scoreboard.js";
import { loadModel } from "./model.js";
import { board } from "./board.js";
import { pick, OURS } from "./parts.js";
import { keep, wide, redraw, showing, isHere } from "./shell.js";

// ---------------------------------------------------------------- one game, in the shape the lists use
const between = (b) => /HALFTIME|END_PERIOD/.test(b.name || "");
// the clock as briefly as it reads: "3rd 4:12", "Half", "End 3rd". College overtime has no clock.
const clockOf = (b) => (/HALFTIME/.test(b.name || "") ? "Half" : between(b) ? `End ${qName(b.q)}` : CFB && b.q >= 5 ? qName(b.q) : `${qName(b.q)} ${b.disp || ""}`);
// last name only, with a suffix that belongs to it ("Marvin Harrison Jr." reads "Harrison Jr.")
const lastName = (n) => { const w = String(n || "").trim().split(/\s+/); return w.slice(w.length > 2 && /^(jr|sr|ii|iii|iv|v)\.?$/i.test(w[w.length - 1]) ? -2 : -1).join(" "); };
const bowl = (note) => note.replace(/ (?:Presented|Pres\.) by.*/i, "").replace("College Football Playoff", "CFP");
// a line about the game: its bowl, a neutral city, weather that matters, a team with nothing left to play for,
// and the down and distance while it's on
function tagOf(x, state, sb) {
  const out = [x.note && bowl(x.note), x.neutral && x.city], sit = state === "in" && !between(sb) ? sb.sit : null;
  if (state === "pre") {
    if (wxNotable(x.wx)) out.push(wxText(x.wx));
    for (const k of ["away", "home"]) if (isNum(x[`settled_${k}`])) out.push(`${x[k]} locked into the ${ord(x[`settled_${k}`])} seed`);
  }
  if (sit && sit.dd && sit.spot) out.push(`${sit.dd} at ${sit.spot}`);
  return out.filter(Boolean).join(", ");
}
// x is a record of games.json. A game that's on, or just over, takes its score from the scoreboard.
function toGame(x) {
  const sb = liveOK(x) ? SB.map.get(String(x.id)) : null, done = isNum(x.home_pts);
  const state = done || (sb && sb.state === "post") ? "post" : sb && sb.state === "in" ? "in" : "pre";
  const w = state === "in" ? boardWP(sb, x) : null;   // the home team's chance now
  const g = { id: String(x.id), start: x.date, state, home: x.neutral ? "" : "b", raw: x, p: 1 - (isNum(w) ? w : x.p_home), tag: tagOf(x, state, sb),
    // from the visitor's side: our margin, and the betting line, which is the home team's (−3 means it gives three points)
    spreads: [isNum(x.margin) ? -x.margin : null, isNum(x.line) ? x.line : null], made: isNum(x.pts_away) && isNum(x.pts_home) ? `${Math.round(x.pts_away)}–${Math.round(x.pts_home)}` : "" };
  const side = (k) => {
    const pts = done ? x[`${k}_pts`] : state === "pre" ? null : sb[k].score;
    return { t: TEAMS[x[k]] || { team: x[k], rank: 999 }, name: x[k], rank: pollRank(x[k]), pts: isNum(pts) ? Math.round(pts) : "",
      has: state === "in" && !between(sb) && !!sb.sit && sb.sit.poss === sb[k].id };
  };
  g.a = side("away"); g.b = side("home");
  if (state === "post") g.won = g.a.pts > g.b.pts ? "a" : g.b.pts > g.a.pts ? "b" : "";
  if (state === "in") g.clock = clockOf(sb);
  g.href = state !== "pre" && liveOK(x) ? href("game", g.id) : TEAMS[x.away] && TEAMS[x.home] ? labHref(x.away, x.home, x.neutral ? "n" : "b", x.stype === 3) : "";
  return g;
}

// ---------------------------------------------------------------- the page
// college picks: a level or a conference, and only the games with a ranked team. They stick between visits,
// and the address has them too.
const KEY = "hike2vec-games-cfb", S = { conf: CFB ? "FBS" : "", ranked: CFB, week: "" };
if (CFB) try { const v = JSON.parse(localStorage.getItem(KEY) || "{}"); if (typeof v.conf === "string") S.conf = v.conf; if (typeof v.ranked === "boolean") S.ranked = v.ranked; } catch (e) { /* storage blocked */ }
const save = () => { try { localStorage.setItem(KEY, JSON.stringify({ conf: S.conf, ranked: S.ranked })); } catch (e) { /* ignore */ } };
// "Sun 1:00 PM", with the date once it's more than a few days away
const kickoff = (iso) => { const d = new Date(iso), far = d - Date.now() > 6 * 864e5; return isNaN(d) ? "Time not set" : `${inTZ(d, far ? { weekday: "short", month: "short", day: "numeric" } : { weekday: "short" })} ${inTZ(d, { hour: "numeric", minute: "2-digit" })}`; };
const at = (x) => { const t = Date.parse(x.date); return isNaN(t) ? Infinity : t; };
const SPREADS = [["Ours", OURS], ["Line", "The betting line for the same team."]];

// What a forecast is made of, for the columns on a computer. A phone never needs that code.
let parts;
const loadParts = () => Promise.all([import("./matchup.js"), loadModel()]).then(([m]) => { parts = m.gameParts; }, () => {});

// aside: the list that stays open beside a game (shell.js). It leaves the address alone.
async function viewGames(args, params, aside = false) {
  const [d] = await Promise.all([get("games.json"), teams(), wide.matches && !aside ? loadParts() : null]);
  const done = new Set(d.results.map((x) => String(x.id))), byWeek = new Map();
  for (const x of [...d.results, ...d.upcoming.filter((x) => !done.has(String(x.id)))]) { if (!byWeek.has(x.label)) byWeek.set(x.label, []); byWeek.get(x.label).push(x); }
  const weeks = [...byWeek.keys()], team = (n) => TEAMS[n] || {}, ranked = (x) => !!pollRank(x.home) || !!pollRank(x.away);
  const inside = (x) => !S.conf || inConf(team(x.home), S.conf) || inConf(team(x.away), S.conf), fits = (x) => !CFB || (inside(x) && (!S.ranked || ranked(x)));
  const confs = (lvl) => [...new Set(RATINGS.teams.filter((t) => t.conf === lvl).map((t) => t.div))].filter(Boolean).sort().map((c) => [`${lvl}:${c}`, c]), fbs = confs("FBS"), fcs = confs("FCS");
  if (CFB && !aside && (params.has("show") || params.has("conf"))) { S.ranked = params.get("show") !== "all"; S.conf = params.get("conf") || "FBS"; }
  if (CFB && !["", "FBS", "FCS", ...[...fbs, ...fcs].map(([v]) => v)].includes(S.conf)) S.conf = "";   // "all" is every level
  // the page opens on the first week with a game left to show
  const left = (w, f) => byWeek.get(w).some((x) => !isNum(x.home_pts) && f(x)), usual = () => weeks.find((w) => left(w, fits)) || weeks.find((w) => left(w, () => true)) || weeks[weeks.length - 1] || "", now = usual();
  const has = (week) => (byWeek.get(week) || []).some((x) => { const to = toGame(x).href; return to && isHere(to); });   // the game the list is beside
  S.week = aside ? [S.week, ...weeks].find(has) || now : weeks.includes(params.get("week")) ? params.get("week") : now;
  const saved = () => { save(); if (!aside) keep({ week: S.week === usual() ? "" : S.week, show: S.ranked === CFB ? "" : "all", conf: !CFB || S.conf === "FBS" ? "" : S.conf || "all" }); };
  const page = board(() => {
    if (wide.matches && !aside && !parts) loadParts().then(() => { if (parts && showing(page)) redraw(); });   // a tablet that was turned on its side
    const all = byWeek.get(S.week) || [], before = weeks[weeks.indexOf(S.week) - 1];
    const games = all.filter(fits).map(toGame).sort((x, y) => at(x.raw) - at(y.raw) || x.a.t.rank + x.b.t.rank - y.a.t.rank - y.b.t.rank);
    return {
      title: "Games", periods: weeks.map((w) => ({ key: w, label: w.replace(" and playoff", ""), games: w === S.week ? games : [] })), cur: S.week, pick: (v) => { S.week = v; saved(); },
      spreads: SPREADS, group: (g) => kickoff(g.start),
      filters: CFB ? pick("show", [["1", "Ranked teams"], ["0", "All games"]], S.ranked ? "1" : "0", "Which games")
        + pick("conf", [["", "All of college"], ["FBS", "FBS"], ["FCS", "FCS"], { label: "FBS conferences", opts: fbs }, { label: "FCS conferences", opts: fcs }], S.conf, "Level or conference") : "",
      hidden: CFB && S.ranked ? all.filter((x) => inside(x) && !ranked(x)).map(toGame).filter((g) => g.state === "in").length : 0,
      // a conference or the FCS means all its games: the polls only rank FBS teams
      set: { show(v) { S.ranked = v === "1"; saved(); }, conf(v) { S.conf = v; if (v && v !== "FBS") S.ranked = false; saved(); } },
      earlier: before && S.week === now ? { key: before, label: `${before} results`, games: () => byWeek.get(before).filter(fits).map(toGame) } : null,
      empty: `<p class="none">${all.length ? `No games for these picks. <button class="link" data-set="show" data-v="0">Show all ${all.length}</button>` : "No games scheduled."}</p>`,
      parts,
    };
  }, aside);
  SB.subs.add(page.news);
  if (Date.now() - SB.at > 25000) sbTick();
  page.leave = () => SB.subs.delete(page.news);
  return page;
}

export { viewGames, toGame, SPREADS, kickoff, lastName };
