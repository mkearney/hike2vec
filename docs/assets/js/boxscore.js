// The football box score: what its columns are, and each player's numbers from the feed, with expected points from the
// plays. box.js draws it.

import { isNum } from "./util.js";
import { CFB } from "./league.js";
import { get, playerHref } from "./data.js";
import { col } from "./table.js";
import { nameParts, liveStats } from "./live.js";

const n = (k, label, tip, up = 0, more = {}) => col(k, label, 0, up, tip, more), one = (k, label, tip, up = 0, more = {}) => col(k, label, 1, up, tip, more);
// made and attempted, sorted by how many were made
const pair = (k, label, tip) => n(k, label, tip, 0, { show: (r) => `${r[k]}/${r[`${k}a`]}` });
const half = (k, label, tip) => n(k, label, tip, 1, { show: (r) => String(r[k]) });   // two players can split one
const epa = (what) => [one("epa", "EPA", `Expected points added on the player’s ${what}: how much the plays raised the points the team should score.`, 1, { sign: true }),
  n("ok", "Success", `Share of the player’s ${what} that added expected points.`, 1, { show: (r) => `${Math.round(r.ok)}%` })];
const long = (what) => n("long", "Long", `Longest ${what}, in yards.`), td = n("td", "TD", "Touchdowns."), back = (what) => [n("yds", "Yards", `${what} return yards.`), n("num", "Returns", `${what} returns.`), one("avg", "Avg", "Yards a return."), long("return"), td];

// Each table: its name, the feed's category, what it's sorted by, its columns, the feed's name for each number (made and
// attempted come as one), and what the player did on the plays that count toward expected points
const TABLES = {
  "": [
    ["pass", "Passing", "passing", "yds", [n("yds", "Yards", "Passing yards."), pair("cmp", "C/A", "Completions and attempts."), td, n("int", "INT", "Interceptions thrown."), ...epa("passes, sacks, and scrambles"), one("avg", "Y/A", "Yards an attempt."), n("sacked", "Sacks", "Times sacked."),
      one("qbr", "QBR", "Total quarterback rating, from 0 to 100. 50 is average."), one("rating", "Rating", "Passer rating, from 0 to 158.3.")],
      { yds: "passingYards", cmp: "completions/passingAttempts", td: "passingTouchdowns", int: "interceptions", avg: "yardsPerPassAttempt", sacked: "sacks-sackYardsLost", qbr: "adjQBR", rating: "QBRating" }, "db"],
    ["rush", "Rushing", "rushing", "yds", [n("yds", "Yards", "Rushing yards."), n("num", "Runs", `Runs, with scrambles${CFB ? ", sacks," : ""} and kneel-downs.`), td, long("run"), ...epa("designed runs. Scrambles count as passing plays"), one("avg", "Y/R", "Yards a run.")],
      { yds: "rushingYards", num: "rushingAttempts", td: "rushingTouchdowns", long: "longRushing", avg: "yardsPerRushAttempt" }, "ru"],
    ["catch", "Receiving", "receiving", "yds", [n("yds", "Yards", "Receiving yards."), n("num", "Catches", "Catches."), n("tgt", "Targets", "Passes thrown to the player."), td, long("catch"), epa("targets")[0], one("avg", "Y/C", "Yards a catch.")],
      { yds: "receivingYards", num: "receptions", tgt: "receivingTargets", td: "receivingTouchdowns", long: "longReception", avg: "yardsPerReception" }, "tg"],
    ["fumble", "Fumbles", "fumbles", "num", [n("num", "Fumbles", "Fumbles."), n("lost", "Lost", "Fumbles the other team recovered.")], { num: "fumbles", lost: "fumblesLost" }],
  ],
  defense: [
    ["defense", "", "defensive", "num", [n("num", "Tackles", "Tackles, with assists.", 1), n("solo", "Solo", "Tackles made alone.", 1), half("sacks", "Sacks", "Sacks."), half("tfl", "TFL", "Tackles for a loss."), n("hits", "QB hits", "Hits on the quarterback.", 1), n("hurries", "Hurries", "Times the player hurried the quarterback.", 1),
      n("pd", "PD", "Passes defended: broken up or knocked down.", 1), n("int", "INT", "Interceptions.", 1), n("fr", "FR", "Fumbles recovered.", 1), n("td", "TD", "Touchdowns.", 1)],
      { num: "totalTackles", solo: "soloTackles", sacks: "sacks", tfl: "tacklesForLoss", hits: "QBHits", hurries: "hurries", pd: "passesDefended", td: "defensiveTouchdowns" }],
  ],
  kicking: [
    ["kick", "Kicking", "kicking", "pts", [n("pts", "Pts", "Points."), pair("fg", "FG", "Field goals made and attempted."), pair("xp", "XP", "Extra points made and attempted."), long("field goal")],
      { pts: "totalKickingPoints", fg: "fieldGoalsMade/fieldGoalAttempts", xp: "extraPointsMade/extraPointAttempts", long: "longFieldGoalMade" }],
    ["punt", "Punting", "punting", "avg", [one("avg", "Avg", "Yards a punt."), n("num", "Punts", "Punts."), n("in20", "In 20", "Punts that left the other team inside its own 20."), n("tb", "TB", "Touchbacks."), long("punt")],
      { avg: "grossAvgPuntYards", num: "punts", in20: "puntsInside20", tb: "touchbacks", long: "longPunt" }],
    ["kr", "Kick returns", "kickReturns", "yds", back("Kick"), { yds: "kickReturnYards", num: "kickReturns", avg: "yardsPerKickReturn", long: "longKickReturn", td: "kickReturnTouchdowns" }],
    ["pr", "Punt returns", "puntReturns", "yds", back("Punt"), { yds: "puntReturnYards", num: "puntReturns", avg: "yardsPerPuntReturn", long: "longPuntReturn", td: "puntReturnTouchdowns" }],
  ],
};

let pages = null;   // who has a page on the site, by id
const load = async () => { const d = await get("players.json", true); pages = new Map((d ? d.players : []).map((p) => [String(p.id), p])); };

const sum = (xs, k) => xs.reduce((s, x) => s + (x[k] || 0), 0);
function read(s, stats, names) {
  const r = {};
  for (const [k, name] of Object.entries(names)) {
    const v = String(stats[s.keys.indexOf(name)] ?? ""), m = /^(-?[\d.]+)(?:[/-](\d+))?$/.exec(v);
    r[k] = m ? +m[1] : null;
    if (m && m[2]) r[`${k}a`] = +m[2];
  }
  if (r.long === 0) r.long = null;   // no field goal made, say
  return r;
}

// Whose plays are whose. The box score has full names and the plays mostly have "P.Mahomes", or both for one player in
// college. A name that fits two players on the team counts for neither.
function playsOf(team, people, all) {
  const who = people.map((a) => ({ id: String(a.id), ...nameParts(a.displayName || "") })), mine = new Map(), total = {};
  for (const p of all) {
    if (p.team !== team) continue;
    const fits = who.filter((w) => w.last === p.who.last && (p.who.ini ? w.first.startsWith(p.who.ini) : !p.who.first || p.who.first === w.first)), one = fits.length === 1 ? mine.get(fits[0].id) || {} : null;
    for (const to of [total, one]) if (to) for (const role of ["db", "ru", "tg"]) {
      const t = (to[role] ||= { n: 0, epa: 0, ok: 0, sacked: 0 });
      for (const k of Object.keys(t)) t[k] += p[role][k];
    }
    if (one) mine.set(fits[0].id, one);
  }
  return { mine, total };
}

function tables(G, part) {
  const teams = G.box.map((b) => ({ t: G.T[String((b.team || {}).id)], by: Object.fromEntries((b.statistics || []).map((s) => [s.name, s])) })).filter((x) => x.t);
  const people = (s) => ((s && s.athletes) || []).filter((a) => a.athlete && a.stats && a.stats.length && (a.athlete.displayName || "").trim() !== "Team"), all = part ? [] : (G.stats ||= liveStats(G)).players;
  const out = teams.flatMap(({ t, by }) => {
    const roster = new Map(["passing", "rushing", "receiving"].flatMap((k) => people(by[k])).map((a) => [String(a.athlete.id), a.athlete])), { mine, total } = playsOf(t.id, [...roster.values()], all);
    const rated = (r, of, role) => { const x = role && of && of[role]; return x && x.n ? { ...r, epa: x.epa, ok: (100 * x.ok) / x.n, tgt: r.tgt ?? x.n, sacked: r.sacked ?? x.sacked } : r; };
    const named = (a) => { const p = pages && pages.get(String(a.id)); return { id: String(a.id), name: a.displayName, href: p ? playerHref(p) : "" }; };
    return TABLES[part].map(([kind, title, from, main, cols, names, role]) => {
      const s = by[from], rows = people(s).map((a) => ({ ...named(a.athlete), ...rated(read(s, a.stats, names), mine.get(String(a.athlete.id)), role) })), foot = rows.length > 1 && (s.totals || []).length ? rated(read(s, s.totals, names), total, role) : null;
      if (kind === "pass" && foot) foot.yds = sum(rows, "yds");   // the feed takes the yards lost to sacks off the team's
      if (kind === "defense") for (const [k, cat, name] of [["int", "interceptions", "interceptions"], ["fr", "fumbles", "fumblesRecovered"]]) {   // these come on their own
        for (const r of rows) r[k] = 0;
        for (const a of people(by[cat])) {
          const got = read(by[cat], a.stats, { got: name, own: "fumbles" });
          let r = rows.find((x) => x.id === String(a.athlete.id));
          if (!r && k === "int") rows.push((r = { ...named(a.athlete), num: 0, fr: 0 }));
          if (r) r[k] = got.got || 0;
        }
        if (foot) foot[k] = sum(rows, k);
      }
      return { kind, title, team: t, cols, main, total: foot, rows: kind === "fumble" ? rows.filter((r) => r.num) : rows };
    }).filter((x) => x.rows.length);
  });
  // college box scores leave out sacks taken and targets, so those are counted from the plays, and shown when they add up
  const of = (kind) => out.filter((x) => x.kind === kind), sacks = (t) => { const o = teams.find((x) => x.t !== t), s = o && o.by.defensive; return s && s.totals && s.totals.length ? read(s, s.totals, { n: "sacks" }).n : null; };
  const hide = { pass: of("pass").some((x) => sum(x.rows, "sacked") !== sacks(x.team)) ? "sacked" : "", catch: of("catch").some((x) => x.rows.some((r) => (r.tgt ?? 0) < r.num)) ? "tgt" : "" };
  return out.map((x) => ({ ...x, cols: x.cols.filter((c) => c.k !== hide[x.kind] && of(x.kind).some((y) => y.rows.some((r) => (part === "defense" ? r[c.k] : isNum(r[c.k]))))) }));   // on defense, a number that nobody has yet is left out
}

const box = { tables, load, twoUp: true, parts: [["", "Offense"], ["defense", "Defense"], ["kicking", "Kicking"]] };
export { box };
