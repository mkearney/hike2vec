// A team's own page: its Power, every game of the season, the next one, and everything behind the rating.

import { $, esc, isNum, fmt, sgn, pct, ord, slugify, inTZ, pctRank } from "../js/util.js";
import { CFB, REG_WEEKS, href } from "../js/league.js";
import { get, teams, TEAMS, RATINGS, style, arch, rec, pollRank, liveOK, labHref } from "../js/data.js";
import { liveModel } from "../js/live.js";
import { SB, sbTick } from "../js/scoreboard.js";
import { field } from "../js/field.js";
import { teamVars, css, TRAIL, LINE } from "./colors.js";
import { ICON, lead, gameList, strip, words, sheet } from "./parts.js";
import { facts, injuries, schedule, season, slate } from "./profile.js";
import { peers } from "./teams.js";
import { toGame, kickoff, lastName } from "./games.js";
import { playerHref } from "./player.js";
import { redraw, keep } from "./shell.js";
import { col, table, settle, sortBy, opened } from "./table.js";

const TITLE = CFB ? "national title" : "Super Bowl", FINAL = CFB ? "title game" : "Super Bowl";

// ---------------------------------------------------------------- the two ends of the field
// One field for each part of the game. The ball gets further for a better rank.
// [name, field, 1 if a higher number is better, what the number is, digits, what it's multiplied by]
const EPA = "Expected points added (EPA) per", ENDS = {
  o: ["Offense", [["Scoring", "off", 1, "Points a game against an average defense", 1], ["Passing", "pass_o", 1, `${EPA} dropback, compared with average`, 3], ["Running", "rush_o", 1, `${EPA} run, compared with average`, 3],
    ["Play success", "sr_o", 1, "Share of plays that add expected points, in percentage points above average", 1, 100]]],
  d: ["Defense", [["Scoring", "def", -1, "Points allowed a game against an average offense", 1], ["Passing", "pass_d", -1, `${EPA} dropback allowed, compared with average`, 3], ["Running", "rush_d", -1, `${EPA} run allowed, compared with average`, 3],
    ["Play success", "sr_d", -1, "Share of opponents’ plays that add expected points, in percentage points above average", 1, 100]]],
};
function end(t, side, all) {
  const [title, rows] = ENDS[side];
  const row = ([label, k, s, what, d, by = 1]) => {
    const xs = all.map((x) => x[k]).filter(isNum), p = pctRank(xs, t[k]), at = 1 + xs.filter((v) => s * (v - t[k]) > 0).length;
    return strip(label, field(10, 11 + 98 * (s > 0 ? p : 1 - p), "one"), ord(at), `${what}: ${(label === "Scoring" ? fmt : sgn)(by * t[k], d)}, ${ord(at)} of ${xs.length}.`);
  };
  return `<section class="sec"><h2>${title}</h2><div class="strips turf one" style="${css(teamVars(t, TRAIL))}">${rows.filter(([, k]) => isNum(t[k])).map(row).join("")}</div></section>`;
}

// ---------------------------------------------------------------- who plays
// Everyone with enough plays to judge, by Impact in the role where it's highest
const ROLE = { db: ["dropback", "pass"], rush: ["run", "rush"], tgt: ["target", "rec"] }, num = (k, label, d, tip, more) => col(k, label, d, 1, tip, more), sign = { sign: true };
const mainRole = (p) => Object.keys(ROLE).filter((k) => p[`${k}_n`]).sort((a, b) => (p[`${b}_imp`] ?? -9) - (p[`${a}_imp`] ?? -9))[0];
const WPA = CFB ? [] : [num("wpa", "WPA", 2, "Win probability added: how many wins the player’s plays and snaps were worth this season, compared with an average player at the position.", sign)], POS = col("pos", "Pos", "word", 0, "Position."), GAMES = col("g", "Games", 0, 0, "Games played.");
const SIDES = {
  "": { rows: (ps) => ps.filter((p) => (p.db_n || 0) + (p.rush_n || 0) + (p.tgt_n || 0) >= 10).map((p) => { const k = mainRole(p); const [what, stat] = ROLE[k]; return { ...p, imp: p[`${k}_imp`], val: p[`${k}_val`], n: p[`${k}_n`], what: `${what}${p[`${k}_n`] === 1 ? "" : "s"}`, yds: p[`${stat}_yds`], td: p[`${stat}_td`] }; }),
    cols: [...WPA, num("val", "Value", 3, "Expected points added (EPA) per play in the player’s main role, compared with what an average offense gets from the same defenses.", sign), num("imp", "Impact", 2, "Points a game the player adds over a typical backup in that role.", sign),
      num("yds", "Yards", 0, "Yards in the player’s main role: passing, rushing, or receiving."), num("td", "TD", 0, "Touchdowns in the player’s main role."), POS, col("n", "Plays", 0, 0, "Plays in the player’s main role: dropbacks, designed runs, or targets.", { show: (p) => `${p.n} <small>${p.what}</small>` }), GAMES] },
  d: { rows: (ps) => ps.filter((p) => p.def_g >= 3).map((p) => ({ ...p, imp: p.def_imp, val: p.def_val })),
    cols: [...WPA, num("val", "Value", 2, "Points a game from the plays the player is credited with: sacks, interceptions, forced fumbles, pass breakups, quarterback hits, and a quarter credit for tackles that stop a play.", sign), num("imp", "Impact", 2, "The player’s Value minus what a below-average regular at the same position makes, in points a game.", sign),
      num("tackles", "Tackles", 0, "Tackles."), num("sacks", "Sacks", 1, "Sacks."), num("ints", "INT", 0, "Interceptions."), POS, GAMES] },
};

// ---------------------------------------------------------------- the page
const day = (iso) => inTZ(new Date(iso), { month: "short", day: "numeric" }, "toLocaleDateString"), odds = (p) => pct(p, p > 0 && p < 0.1 ? 1 : 0), lower = (s) => String(s || "").toLowerCase();
const NEAR = 5;   // how many games the schedule shows on each side of today, and how many seasons
// who starts at quarterback, what that changes, and when the usual starter could be back. `named` means the four numbers
// at the top already say who starts.
function starter(t, link, named) {
  const asks = t.qb_status === "Questionable", left = /^no longer/.test(t.qb_usual_status || "");
  return [t.qb && !named && ["Quarterback", link(t.qb, t.qb_id), `${sgn(t.qb_val, 3)} EPA a dropback`, "The expected starter, and the expected points the player adds per dropback, compared with an average starter."],
    t.qb && Math.abs(t.qb_pts || 0) >= 0.3 && ["Against recent starters", `${sgn(t.qb_pts)} points`, "", "Points a game this starter adds or costs, compared with whoever has started the team’s recent games."],
    t.qb_changed && t.qb_usual && ["Started last game", link(t.qb_usual), left ? "off the roster" : t.qb_usual_status !== "Active" ? esc(lower(t.qb_usual_status)) : ""],
    t.qb_reg && ["Usual starter", link(t.qb_reg), esc(lower(t.qb_reg_status || "injured"))],
    t.qb_reg && [`${lastName(t.qb_reg)} back`, `${pct(t.qb_reg_po)}`, `${pct(t.qb_reg_next)} next game, by the playoffs`, "How fast injured starters have come back since 2008. The playoff odds play out both."],
    isNum(t.qb_p) && t.qb_alt && [`${lastName(asks ? t.qb : t.qb_alt)} starts`, pct(asks ? t.qb_p : 1 - t.qb_p), "questionable", `How often ${asks ? "starters" : "regulars coming back"} listed as questionable have started since 2016. The next game is priced with both quarterbacks.`]];
}

async function viewTeam([slug], params) {
  await Promise.all([teams(), style()]);
  const t = RATINGS.teams.find((x) => x.slug === slug || slugify(x.team) === slug);
  if (!t) return { title: "Team not found", html: () => `<h1 class="sr">Team not found</h1><p class="none">There’s no team at this address. <a class="link" href="${href("ratings")}">All teams</a></p>` };
  const [d] = await Promise.all([get(`teams/${slug}.json`), get("games.json", true), liveModel()]), name = t.team, all = peers(RATINGS.teams, t.conf);
  const S = { side: params.get("side") === "d" ? "d" : "", all: false, years: false, ...opened(params) };
  const at = (k, s = 1) => (isNum(t[k]) ? ord(1 + all.filter((x) => isNum(x[k]) && s * (x[k] - t[k]) > 0).length) : "");
  const ids = new Map(d.players.map((p) => [p.name, p.id])), link = (who, id = ids.get(who)) => (id ? `<a href="${esc(playerHref({ team: name, id }))}">${esc(who)}</a>` : esc(who));

  // Two of the four numbers are the playoffs, for a team that can still make them. Once the regular season is over, that's
  // the chance to reach the last game.
  const alive = t.p_playoffs > 0 || (!CFB && isNum(t.p_playoffs)), set = CFB ? t.p_playoffs === 1 : RATINGS.wk_now > REG_WEEKS, hard = at("sos"), SOS = `The average Power of the opponents. 1st is the hardest. ${CFB ? `Ranked among ${t.conf} teams.` : ""}`;
  const four = [["Offense", fmt(t.off), at("off"), "Points a game against an average defense."], ["Defense", fmt(t.def), at("def", -1), "Points allowed a game against an average offense. Lower is better."],
    ...(alive ? [set ? [CFB ? "Final" : "Super Bowl", odds(t.p_sb), t.p_sb ? at("p_sb") : "", `Chance to reach the ${FINAL}.`] : ["Playoffs", pct(t.p_playoffs), isNum(t.proj_w) ? `${fmt(t.proj_w)} wins` : "", "Chance to make the playoffs, and the wins we expect by the end of the season."],
      ["Title", odds(t.p_champ), t.p_champ ? at("p_champ") : "", `Chance to win the ${TITLE}.`]]
      : [["Schedule", sgn(t.sos), hard, SOS], ...(t.qb ? [["Quarterback", sgn(t.qb_val, 2), link(lastName(t.qb), t.qb_id), "Expected points the starter adds per dropback, compared with an average starter."]] : [])])];
  const styles = [["Offense", arch("offense", t.off_arch)], ["Defense", arch("defense", t.def_arch)]].filter((x) => x[1]).map(([label, a]) => [`${label} style`, esc(a.name), "", a.desc]);
  const about = facts([...four, ...starter(t, link, !alive), alive && ["Schedule", sgn(t.sos), hard, SOS], alive && !set && [CFB ? "Final" : "Super Bowl", odds(t.p_sb), "", `Chance to reach the ${FINAL}.`], isNum(t.rank_cfp) && ["CFP ranking", ord(t.rank_cfp)], isNum(t.rank_ap) && ["AP poll", ord(t.rank_ap)], ...styles]);

  const fixture = (x) => {
    const home = x.home === name, opp = home ? x.away : x.home, o = TEAMS[opp], done = isNum(x.home_pts), [us, them] = home ? [x.home_pts, x.away_pts] : [x.away_pts, x.home_pts];
    return { id: x.id, done, when: x.stype === 3 ? day(x.date) : x.label.replace("Week ", "Wk "), away: !home && !x.neutral, t: o, name: opp, rank: pollRank(opp), won: !done || us === them ? null : us > them, p: home ? x.p_home : 1 - x.p_home,
      res: done ? `${us > them ? "W" : us < them ? "L" : "T"} ${us}–${them}${x.ot ? " OT" : ""}` : isNum(x.margin) ? sgn(home ? -x.margin : x.margin) : "",
      href: done && liveOK(x) ? href("game", x.id) : !o ? "" : done ? href("team", o.slug) : labHref(name, opp, x.neutral ? "n" : home ? "a" : "b", x.stype === 3) };
  };
  const list = d.schedule.map(fixture), left = list.filter((g) => !g.done), over = list.filter((g) => g.done).reverse(), next = () => { const x = d.schedule.find((y) => !isNum(y.home_pts)); return x ? toGame(x) : null; };
  const hurting = d.injuries.filter((x) => x.status && x.status !== "Active").map((x) => ({ name: x.player, href: ids.get(x.player) ? playerHref({ team: name, id: ids.get(x.player) }) : "", maybe: /questionable|doubtful|day/i.test(x.status), kind: lower(x.status), what: x.pos, note: lower(x.detail) === lower(x.status) ? "" : x.detail }));
  const more = (key, open, label, few) => `<button class="then" data-set="${key}" data-v="${open ? "" : 1}">${open ? few : label}</button>`;
  const html = () => {
    const g = next(), few = S.all ? list.length : NEAR, V = SIDES[S.side], rows = V.rows(d.players), years = d.history.slice().reverse(), seen = S.years ? years : years.slice(0, NEAR);
    return `<div class="open"><div>${lead(t, { name, sub: esc([CFB ? (pollRank(name) ? `No. ${pollRank(name)}` : "") : t.name.replace(name, "").trim(), rec(t).replaceAll("-", "–"), `${t.div}${t.conf === "FCS" ? " (FCS)" : ""}`].filter(Boolean).join(", ")), num: sgn(t.power), cap: `Power, ${ord(t.rank)} of ${RATINGS.teams.length}` })}
        ${about}</div>
      <div><div class="slate" style="${css(teamVars(t, TRAIL))}"></div>
        ${g ? `<section class="sec"><div class="hd"><h2>${g.state === "in" ? "On now" : g.state === "post" ? "Just over" : "Next"}</h2><a href="${href("matchup")}?a=${encodeURIComponent(name)}">Other matchups ${ICON.right}</a></div>${gameList(["Proj", "Model", "Line", "Win %"], [[kickoff(g.start), [g]]])}</section>` : ""}${injuries(hurting, CFB ? "Availability" : "Injuries")}</div></div>
      <div class="both">${end(t, "o", all)}${end(t, "d", all)}</div>
      <section class="sec"><div class="hd"><h2>Players</h2>${words("side", [["", "Offense"], ["d", "Defense"]], S.side)}</div>
        ${table({ id: `players${S.side}`, rows, cols: V.cols, main: "imp", state: S, least: 142, first: `<b>${rows.length} players</b>`, who: (p) => ({ id: p.id, href: playerHref(p), team: t, bare: true, name: p.name }), empty: `<p class="none">Nobody has enough plays yet.</p>` })}
        <a class="then" href="${href("players")}?team=${encodeURIComponent(name)}">All their numbers ${ICON.right}</a></section>
      <div class="both"><section class="sec" style="${css(teamVars(t))}"><h2>Schedule</h2>${schedule([["To come", "Spread", left.slice(0, few)], ["Results", "Score", over.slice(0, few)]])}
        ${list.length > left.slice(0, NEAR).length + over.slice(0, NEAR).length ? more("all", S.all, `All ${list.length} games`, "Fewer games") : ""}</section>
      <div>${d.power.length > 1 ? `<section class="sec"><h2>Through the season</h2><div class="run" style="${css(teamVars(t, LINE))}"></div></section>` : ""}
      ${years.length ? `<section class="sec"><h2>Every season</h2>${sheet(["Season", "W-L", "Net", "EPA", "Postseason"], seen.map((h) => [h.season, rec(h).replaceAll("-", "–"), sgn(h.net), sgn(h.epa_net, 3), esc(h.post || "")]))}${years.length > NEAR ? more("years", S.years, `All ${years.length} seasons`, "Fewer seasons") : ""}</section>` : ""}</div></div>`;
  };
  // every game of the season, drawn at the top
  const every = d.schedule.map((x) => { const f = fixture(x), home = x.home === name, m = home ? x.margin : -x.margin; return { when: x.stype === 3 ? day(x.date) : x.label, t: f.t, name: f.name, at: f.away ? "at" : "vs", done: f.done, v: f.done ? (home ? 1 : -1) * (x.home_pts - x.away_pts) : m, score: f.done ? f.res : "", p: f.p, m }; });
  // Power before each week's games, from what was known then
  const weeks = d.power.map(([w, p], i) => ({ when: w <= REG_WEEKS ? `Week ${w}` : "Now", v: [p], rank: [i === d.power.length - 1 ? t.rank : null] })), ticks = d.power.map(([w], i) => [i, `${i ? "" : "Week "}${w}`, w]).filter(([, , w]) => w % 4 === 1 && w <= REG_WEEKS).map(([i, l]) => [i, l]);
  const own = () => keep({ side: S.side, sort: S.sort, flip: S.flip }), after = () => { settle(); slate($(".slate"), every, []); season($(".run"), { names: ["Power"], rows: weeks, ticks }); };
  const page = { title: name, html, after, set: { side(v) { Object.assign(S, { side: v, sort: "", flip: false }); own(); return ""; }, all(v) { S.all = !!v; return ""; }, years(v) { S.years = !!v; return ""; }, sort(k) { sortBy(S, k, "imp"); own(); return "glide"; } } };
  // while the next game is on, its score comes from the scoreboard
  const score = () => { const g = next(); return g ? [g.state, g.a.pts, g.b.pts, g.clock, g.p].join() : ""; };
  let was = score();
  const news = () => { const now = score(); if (now !== was) { was = now; redraw(); } };
  SB.subs.add(news); page.leave = () => SB.subs.delete(news);
  if (Date.now() - SB.at > 25000) sbTick();
  return page;
}

export { viewTeam };
