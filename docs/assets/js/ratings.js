// Ratings: the main table of every team.

import { $, esc, isNum, fmt, etTime, sgn, pct, art, pctRank, heat } from "./util.js";
import { app, CFB, AVG } from "./league.js";
import { sortTable } from "./tables.js";
import { seg, onSeg } from "./controls.js";
import { rec, RATINGS, STYLE, style, arch, teamLink, qbChip, confSelect, inConf } from "./data.js";

// ================================================================ RATINGS
const R = { sort: "rank", dir: 1, view: "core", conf: CFB ? "FBS" : "", q: "" };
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
      <div class="page-head"><div>
        <h1>${CFB ? "College Football" : "NFL"} Power Ratings</h1>
        <p class="sub">${r.season} season · ${esc(r.label)} · updated ${esc(etTime(r.updated))}. Power is how many points a team would beat ${AVG} by on a neutral field (0 = average). It comes from the game model, a linear model blended with a small neural network.${CFB ? " FBS and FCS teams are rated on one scale." : ""}</p>
      </div>${art("vector")}</div>
      <div class="controls">
        <input type="search" id="q" placeholder="Search teams…" value="${esc(R.q)}" style="width:200px" aria-label="Search teams">
        ${confSelect("conf", R.conf, r.teams)}
        ${seg("view", views, R.view)}
      </div>
      <div class="card flush tbl-wrap"><table id="tbl" class="ratings-table"></table></div>
      <p class="note">Red is the bottom, clear is the median, and blue is the top. ▲▼ = change in Power since the start of the week. QB = expected starter for the next game; the pill shows the starter's value against the team's recent starters, in points per game. EPA is per play, relative to the league average.</p>`;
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
    { k: "rank", label: "#", cls: "rankcol", asc: true, title: "Rank by Power.", fmt: (t) => `${t.rank}${isNum(t.trend) && Math.abs(t.trend) >= 0.5 ? `<span class="mv ${t.trend > 0 ? "up" : "dn"}" title="Power change this week">${t.trend > 0 ? "▲" : "▼"}${Math.abs(t.trend).toFixed(1)}</span>` : ""}` },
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
