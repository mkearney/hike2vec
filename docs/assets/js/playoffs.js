// Playoffs: every team's chances of each step to the title, as one of the tabs on Teams, the games once they start, and
// the seeds as they stand. The NFL and the College Football Playoff.

import { esc, fmt } from "./util.js";
import { CFB, LG, href } from "./league.js";
import { get, teams, TEAMS, rec } from "./data.js";
import { logo } from "./colors.js";
import { pick, gameList, fold } from "./parts.js";
import { keep, roomy } from "./shell.js";
import { teamTabs, teamRow, confPick, confAsked, inPick, forAddress } from "./teams.js";
import { col, table, settle, sortBy, opened } from "./table.js";
import { toGame, SPREADS } from "./games.js";

// ---------------------------------------------------------------- the columns
const p = (k, label, tip) => col(k, label, "%", 1, `Chance ${tip}.`);
const STEPS = CFB ? [p("p_conf", "Conference", "to win the conference"), p("p_cfp", "Playoff", "to make the 12-team playoff"), p("p_bye", "Bye", "of a top-four seed and a first-round bye"), p("p_qf", "Quarters", "to reach the quarterfinals"), p("p_sf", "Semis", "to reach the semifinals"), p("p_final", "Final", "to reach the title game")]
  : [p("p_playoffs", "Playoffs", "to make the playoffs"), p("p_div", "Division", "to win the division"), p("p_bye", "1 seed", "of the 1 seed, the only bye"), p("p_r_div", "Div round", "to reach the divisional round, where the 1 seed starts"), p("p_r_conf", "Conf title", "to reach the conference title game"), p("p_r_sb", "Super Bowl", "to reach the Super Bowl")];
const title = p("p_champ", "Title", `to win the ${CFB ? "national title" : "Super Bowl"}`), byKey = (k) => STEPS.find((c) => c.k === k);
const record = col("w", "Now", 0, 1, "Wins and losses so far.", { val: (t) => (t.w + (t.t || 0) / 2) / Math.max(1, t.w + t.l + (t.t || 0)), show: (t) => rec(t).replaceAll("-", "–") });
const range = col("w_lo", "Range", 0, 1, "Wins in the middle 80 percent of the simulated seasons.", { show: (t) => `${Math.round(t.w_lo)}–${Math.round(t.w_hi)}` });
const wins = (d) => col("proj_w", "Wins", 1, 1, `Average final wins in ${d.n_sims.toLocaleString()} simulated seasons${CFB ? ", counting the conference title game but not bowls" : ""}.`);
function columns(d, show) {
  if (show) return [...Array.from({ length: d.n_seeds }, (_, i) => col(`s${i}`, String(i + 1), "%", 0, `Chance of the ${i + 1} seed.`, { val: (t) => t.seeds[i] })), CFB ? byKey("p_cfp") : byKey("p_playoffs")];
  const cfp = CFB ? [col("rank_cfp", "CFP", 0, -1, "The committee’s latest ranking.")] : [];
  // In the order of the season where there's room for it all, and on a phone with what matters most first. Once the field
  // is set, every team in it has made the playoffs, and has no more wins to come.
  if (d.official) { const rounds = STEPS.slice(3), before = [...cfp, byKey(CFB ? "p_conf" : "p_div"), byKey("p_bye")]; return roomy.matches ? [record, ...before, ...rounds, title] : [...rounds, title, ...before.reverse(), record]; }
  return roomy.matches ? [record, ...cfp, wins(d), range, ...STEPS, title] : CFB ? [byKey("p_cfp"), byKey("p_final"), title, byKey("p_sf"), byKey("p_qf"), byKey("p_bye"), byKey("p_conf"), ...cfp, wins(d), range, record]
    : [byKey("p_playoffs"), byKey("p_r_sb"), title, byKey("p_div"), byKey("p_bye"), byKey("p_r_div"), byKey("p_r_conf"), wins(d), range, record];
}

// ---------------------------------------------------------------- the field
const plain = (round) => round.replace("First Round", "First round").replace(/(quarter|semi)final$/i, "$&s");
// The games of each round, newest first, with the forecasts from the Games page. A round that's under way is up to three
// lists, since a game's numbers change once it starts.
const PART = [["in", "live"], ["pre", "upcoming"], ["post", "final"]];
function rounds(d, all) {
  const day = (x) => String(x.date).slice(0, 10), found = d.post.map((x) => ({ round: x.round.replace("CFP ", ""), g: all.find((y) => y.home === x.home && y.away === x.away && day(y) === day(x)) })).filter((x) => x.g);
  return [...new Set(found.map((x) => x.round))].reverse().map((r) => {
    const gs = found.filter((x) => x.round === r).map((x) => { const g = toGame(x.g); return { ...g, tag: g.tag.replace(/^CFP .*?( at the |Game)(, )?/, "") }; });
    const lists = PART.map(([state, word]) => [word, gs.filter((g) => g.state === state)]).filter(([, xs]) => xs.length);
    return gameList(SPREADS, lists.map(([word, xs]) => [`${esc(plain(r))}${lists.length > 1 ? ` <small>${word}</small>` : ""}`, xs]));
  }).join("");
}
// the seeds as they stand
const seeds = (names, note, from = 1) => `<ol class="seeds" start="${from}">${names.map((n, i) => { const t = TEAMS[n] || { team: n }; return `<li><i>${i + from}</i><a class="who" href="${href("team", t.slug)}">${logo(t)}<span class="nm" data-abbr="${esc(t.abbr || "")}">${esc(n)}</span></a><small>${rec(t).replaceAll("-", "–")}${note(i + from)}</small></li>`; }).join("")}</ol>`;
const field = (d) => (CFB ? `<div class="pair">${[0, 6].map((k) => seeds(d.today.slice(k, k + 6), (s) => (s < 5 ? ", bye" : s < 9 && !d.official ? ", hosts" : ""), k + 1)).join("")}</div>`
  : `<div class="pair">${Object.entries(d.today).map(([c, names]) => `<div><h3>${esc(c)}</h3>${seeds(names, (s) => (s === 1 ? ", bye" : ""))}</div>`).join("")}</div>`);
const method = (d) => fold("How the playoff odds work", CFB ? `<p>We play out the rest of the FBS season ${d.n_sims.toLocaleString()} times with the game model, conference title games included. Each simulated season also nudges every team’s strength by a random amount, sized by how unsure the ratings are.</p>
    <p>A resume score stands in for the committee: Power minus ${fmt(d.loss_pts, 2)} points per loss, the penalty that best matches ${d.ranking ? `the committee’s latest ranking (${esc(d.ranking)})` : "how committees have ranked teams"}. The five best conference champions get in, and the next seven best teams fill the field. Teams are seeded in order, and the top four get byes. The FCS playoff isn’t simulated.</p>`
  : `<p>We play out the rest of the regular season ${d.n_sims.toLocaleString()} times with the game model. Each simulated season also nudges every team’s strength by a random amount, sized by how unsure the ratings are.</p>
    <p>Division winners get the top four seeds in each conference, then come ${d.n_seeds - 4} wild cards. The higher seed hosts until the Super Bowl. ${d.official ? "The seeds are the official ones." : "Ties follow the NFL’s rules, from head-to-head through strength of victory and schedule. The NFL then compares points, but we flip a coin."}</p>`);

// ---------------------------------------------------------------- the page
async function viewPlayoffs(args, params) {
  const [d, g] = await Promise.all([get("playoffs.json"), get("games.json"), teams()]);
  const S = { conf: confAsked(params), show: params.get("show") === "seeds" && !d.official ? "seeds" : "", ...opened(params) }, main = () => (S.show ? (CFB ? "p_cfp" : "p_playoffs") : "p_champ");
  // the teams in it, once it's set. Before that, in college, the ones with a chance, and at least the best 25.
  const rows = d.teams.filter((t) => TEAMS[t.team]).sort((x, y) => (CFB ? y.p_cfp - x.p_cfp || y.p_conf - x.p_conf || y.power - x.power : y.p_playoffs - x.p_playoffs || y.proj_w - x.proj_w)).filter((t, i) => (d.official ? (CFB ? t.p_cfp : t.p_playoffs) > 0 : !CFB || i < 25 || t.p_cfp >= 0.005 || t.p_conf >= 0.005));
  const games = d.post.length ? rounds(d, [...g.results, ...g.upcoming]) : "";
  const html = () => `<h1 class="sr">Playoffs</h1>${teamTabs("playoffs", S.conf)}
    ${d.official ? "" : `<div class="filters">${confPick(S.conf)}${pick("show", [["", "Chance of each round"], ["seeds", "Chance of each seed"]], S.show, "What to show")}</div>`}
    ${table({ id: `playoffs${S.show}`, all: rows, rows: rows.filter((t) => inPick(TEAMS[t.team], S.conf)), cols: columns(d, S.show), main: main(), state: S, first: d.official ? confPick(S.conf) : "", who: (t) => teamRow(TEAMS[t.team]), empty: `<p class="none">${CFB && S.conf.startsWith("FCS") ? "We don’t simulate the FCS playoff." : `None of these teams ${d.official ? "made it" : "has a chance"}.`}</p>` })}
    ${games ? `<section class="sec"><h2>Games</h2><div class="rounds">${games}</div></section>` : ""}
    <section class="sec"><h2>${d.official ? "The field" : "If the season ended today"}</h2>${field(d)}</section>
    <section class="sec">${method(d)}</section>`;
  const set = (f, how = "glide") => (v) => { f(v); keep({ conf: forAddress(S.conf), show: S.show, sort: S.sort, flip: S.flip }); return how; };
  return { title: `${d.season} ${CFB ? "College Football Playoff" : `${LG} playoffs`}`, html, after: settle,
    set: { conf: set((v) => { S.conf = v; }), show: set((v) => { S.show = v; S.sort = ""; S.flip = false; }, "fade"), sort: set((k) => sortBy(S, k, main())) } };
}

export { viewPlayoffs };
