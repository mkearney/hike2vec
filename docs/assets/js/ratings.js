// Ratings: the main table of every team.

import { $, esc, isNum, fmt, stamp, sgn, pct, art, pctRank, heat } from "./util.js";
import { app, CFB, AVG, href } from "./league.js";
import { sortTable } from "./tables.js";
import { seg, onSeg } from "./controls.js";
import { rec, RATINGS, STYLE, style, arch, teamLink, qbChip, confSelect, inConf } from "./data.js";

// ================================================================ RATINGS
// the college top 25 page, made for a phone screenshot (site.py top25_page); on a phone just its share icon
const T25_LINK = `<a class="pill head-link t25-link" href="top25/" title="The top 25 on one screen, for a screenshot"><svg viewBox="0 0 16 16" width="13" height="13" aria-hidden="true"><path d="M8 10V1.9M5.3 4.5 8 1.8l2.7 2.7M5.6 6.6H4.3a1 1 0 0 0-1 1v5.7a1 1 0 0 0 1 1h7.4a1 1 0 0 0 1-1V7.6a1 1 0 0 0-1-1h-1.3" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/></svg><span>Top 25</span></a>`;
// every team's offense against its defense on one chart (epa.js)
const EPA_LINK = `<a class="pill head-link" href="${href("epa")}" title="Every team's offense against its defense, in EPA per play"><svg viewBox="0 0 16 16" width="13" height="13" aria-hidden="true"><path d="M8 1.6v12.8M1.6 8h12.8" fill="none" stroke="currentColor" stroke-width="1.3" stroke-linecap="round" opacity=".5"/><circle cx="11.7" cy="4.3" r="1.8" fill="currentColor"/><circle cx="4.5" cy="5.4" r="1.4" fill="currentColor"/><circle cx="10.6" cy="11.3" r="1.4" fill="currentColor"/><circle cx="4.3" cy="11.7" r="1.1" fill="currentColor"/></svg><span>EPA<span class="hide-sm"> chart</span></span></a>`;
const R = { sort: "rank", dir: 1, view: "core", conf: CFB ? "FBS" : "", q: "" };
// how far a team moved in the Power rank since last week (rank_prev), as on hoop2vec and the Top 25 page
const mv = (t) => {
  if (!isNum(t.rank_prev) || t.rank_prev === t.rank) return "";
  const ch = t.rank_prev - t.rank;
  return `<span class="mv ${ch > 0 ? "up" : "dn"}" title="Power rank change since last week">${ch > 0 ? "▲" : "▼"}${Math.abs(ch)}</span>`;
};
const SR = "Success rate compared with the league average. A play is a success when it adds expected points, and +0.020 means 2 percentage points above average.";
const RVIEWS = {
  core: [["power", "Power", 1, false, `How many points this team would beat ${AVG} by on a neutral field. 0 is average.`, true],
    ["off", "Off", 1, false, "Adjusted points scored per game: what this team would score against an average defense."],
    ["def", "Def", 1, true, "Adjusted points allowed per game: what this team would allow against an average offense. Lower is better."],
    ["epa_o", "EPA/play O", 3, false, "Expected points added per play on offense, compared with the league average and adjusted for opponents.", true],
    ["epa_d", "EPA/play D", 3, true, "Expected points added per play allowed on defense, compared with the league average and adjusted for opponents. Lower is better.", true],
    ["sos", "SOS", 1, false, "Strength of schedule: the average Power of the opponents faced.", true]],
  offense: [["off", "Pts/g", 1, false, "Adjusted points scored per game: what this team would score against an average defense."],
    ["epa_o", "EPA/play", 3, false, "Expected points added per play, compared with the league average and adjusted for opponents.", true],
    ["pass_o", "Pass EPA", 3, false, "Expected points added per dropback, compared with the league average.", true],
    ["rush_o", "Run EPA", 3, false, "Expected points added per designed run, compared with the league average.", true],
    ["sr_o", "Success", 3, false, SR, true]],
  defense: [["def", "Pts/g", 1, true, "Adjusted points allowed per game: what this team would allow against an average offense. Lower is better."],
    ["epa_d", "EPA/play", 3, true, "Expected points added per play allowed, compared with the league average and adjusted for opponents. Lower is better.", true],
    ["pass_d", "Pass EPA", 3, true, "Expected points added per dropback allowed, compared with the league average. Lower is better.", true],
    ["rush_d", "Run EPA", 3, true, "Expected points added per designed run allowed, compared with the league average. Lower is better.", true],
    ["sr_d", "Success", 3, true, `Opponents' ${SR[0].toLowerCase()}${SR.slice(1)} Lower is better.`, true]],
  outlook: CFB
    ? [["rank_cfp", "CFP rank", "r", true, "The committee's latest ranking."], ["proj_w", "Proj. W", 1, false, "Projected wins before bowls, conference title game included."],
      ["p_div", "Conf. title", "p", false, "Chance to win the conference."], ["p_playoffs", "CFP", "p", false, "Chance to make the 12-team College Football Playoff."],
      ["p_bye", "Bye", "p", false, "Chance of a top-four seed and a first-round bye."], ["p_sb", "Title game", "p", false, "Chance to reach the national championship game."],
      ["p_champ", "Win it", "p", false, "Chance to win the national title."]]
    : [["proj_w", "Proj. W", 1, false, "Projected regular-season wins."], ["p_playoffs", "Playoffs", "p", false, "Chance to make the playoffs."],
      ["p_div", "Division", "p", false, "Chance to win the division."], ["p_bye", "1 seed", "p", false, "Chance of the top seed, the only bye."],
      ["p_sb", "Super Bowl", "p", false, "Chance to reach the Super Bowl."], ["p_champ", "Win it", "p", false, "Chance to win the Super Bowl."]],
};
async function viewRatings() {
  await style();
  const r = RATINGS;
  const views = [["core", "Ratings"], ["offense", "Offense"], ["defense", "Defense"], ["outlook", "Outlook"]];
  if (STYLE) views.push(["identity", "Identity"]);
  app.innerHTML = `
      <div class="page-head"><div class="title-row">
        <h1><span class="hide-sm">${CFB ? "College Football" : "NFL"} </span>Power Ratings</h1>${stamp([`${r.season} · ${esc(r.label)}`], r.updated)}
      </div><div class="head-links">${CFB ? T25_LINK : ""}${EPA_LINK}</div>${art("vector")}</div>
      <div class="controls">
        <input type="search" id="q" placeholder="Search teams…" value="${esc(R.q)}" aria-label="Search teams">
        ${confSelect("conf", R.conf, r.teams)}
        ${seg("view", views, R.view)}
      </div>
      <div class="card flush tbl-wrap"><table id="tbl" class="ratings-table stick2"></table></div>`;
  $("#q").addEventListener("input", (e) => { R.q = e.target.value; drawRatings(); });
  $("#conf").addEventListener("change", (e) => { R.conf = e.target.value; drawRatings(); });
  onSeg("view", (v) => { R.view = v; R.sort = "rank"; R.dir = 1; drawRatings(); });
  drawRatings();
}
function drawRatings() {
  const all = RATINGS.teams;
  const q = R.q.toLowerCase();
  const rows = all.filter((t) => inConf(t, R.conf) && (!q || (t.name + " " + t.abbr).toLowerCase().includes(q)));
  const cols = [
    { k: "rank", label: "#", cls: "rankcol", asc: true, title: "Rank by Power.", fmt: (t) => `${t.rank}${mv(t)}` },
    { k: "team", label: "Team", cls: "l", asc: true, fmt: (t) => teamLink(t.team, t) },
    { k: "div", label: CFB ? "Conf" : "Div", cls: "l hide-sm faint", asc: true, title: CFB ? "Conference." : "Division." },
    { k: "w", label: "W-L", title: "Wins and losses.", fmt: (t) => `<span class="faint">${rec(t)}</span>`, val: (t) => t.w - t.l },
  ];
  if (R.view === "identity") {
    const tag = (b, i, c) => { const x = arch(b, i); return x ? `<span class="tag ${c}">${esc(x.name)}</span>` : `<span class="faint">–</span>`; };
    cols.push({ k: "power", label: "Power", title: RVIEWS.core[0][4], fmt: (t) => `<b>${sgn(t.power)}</b>` },
      { k: "off_arch", label: "Offense identity", cls: "l", title: "The offense style this team plays most like, from its play-by-play. The Styles tab describes each one.", fmt: (t) => tag("offense", t.off_arch, "o"), val: (t) => (arch("offense", t.off_arch) || {}).name },
      { k: "def_arch", label: "Defense identity", cls: "l", title: "The defense style this team plays most like, from its play-by-play.", fmt: (t) => tag("defense", t.def_arch, "d"), val: (t) => (arch("defense", t.def_arch) || {}).name });
  } else {
    RVIEWS[R.view].forEach(([k, label, d, inv, title, signed]) => {
      const dist = all.map((t) => t[k]).filter(isNum);
      cols.push({ k, label, title, asc: inv, val: d === "r" ? (t) => t[k] ?? 99 : undefined, fmt: (t) => k === "power" ? `<b>${sgn(t[k])}</b>` : d === "r" ? (isNum(t[k]) ? `<b>${t[k]}</b>` : `<span class="faint">–</span>`) : d === "p" ? `<span class="heat" style="${heat(pctRank(dist, t[k]))}">${pct(t[k])}</span>`
        : `<span class="heat" style="${heat(pctRank(dist, t[k]), inv)}">${signed ? sgn(t[k], d) : fmt(t[k], d)}</span>` });
    });
    if (R.view === "core") cols.push({ k: "qb", label: "QB", cls: "l hide-sm", asc: true, fmt: qbChip, title: "Expected starter for the next game. The pill shows how many points per game better or worse the starter is than the team's recent starters." });
  }
  sortTable($("#tbl"), rows, cols, R, drawRatings);
}

export { viewRatings };
