// Teams: every team and its numbers, with a tab for each set of columns. The address and the data call this page
// "ratings".

import { $, esc, isNum, sgn } from "./util.js";
import { CFB, AVG, href } from "./league.js";
import { teams, RATINGS, style, arch, rec, inConf } from "./data.js";
import { ICON, tabs, pick } from "./parts.js";
import { keep, redraw, drawSide, showing } from "./shell.js";
import { col, table, settle, sortBy, opened, moved } from "./table.js";

// ---------------------------------------------------------------- the columns
const games = (t) => t.w + t.l + (t.t || 0), record = col("w", "W-L", 0, 1, "Wins and losses.", { val: (t) => (t.w + (t.t || 0) / 2) / Math.max(1, games(t)), show: (t) => rec(t).replaceAll("-", "–") });
const power = col("power", "Power", 1, 1, `How many points this team would beat ${AVG} by on a neutral field. 0 is average.`, { sign: true });
const off = (label) => col("off", label, 1, 1, "Points a game against an average defense."), def = (label) => col("def", label, 1, -1, "Points allowed a game against an average offense. Lower is better.");
const EPA = "Expected points added (EPA) per", epa = (k, label, what) => col(k, label, 3, k.endsWith("_o") ? 1 : -1, `${EPA} ${what}, compared with the league average and adjusted for opponents.${k.endsWith("_o") ? "" : " Lower is better."}`, { sign: true });
const success = (k, whose) => col(k, "Success", 1, k === "sr_o" ? 1 : -1, `Success rate: the share of ${whose} plays that add expected points, in percentage points above average.${k === "sr_o" ? "" : " Lower is better."}`, { sign: true, val: (t) => (isNum(t[k]) ? 100 * t[k] : null) });
const kind = (k, block, label) => col(k, label, "word", 0, `The ${block} this team plays most like, from its play-by-play.`, { val: (t) => (arch(block, t[k]) || {}).name });
const VIEWS = {
  ratings: { label: "Ratings", main: "power", cols: [record, off("Off"), def("Def"), power, epa("epa_o", "EPA off", "play on offense"), epa("epa_d", "EPA def", "play allowed on defense"),
    col("sos", "Schedule", 1, 1, "Strength of schedule: the average Power of the opponents faced.", { sign: true }),
    col("qb", "Quarterback", "word", 0, "Expected starter for the next game, and how many points a game better or worse than the team’s recent starters.", { show: (t) => `${esc(t.qb)}${Math.abs(t.qb_pts || 0) < 0.3 ? "" : ` <small>${sgn(t.qb_pts)}</small>`}` })] },
  offense: { label: "Offense", main: "off", cols: [epa("pass_o", "Pass", "dropback"), epa("rush_o", "Run", "designed run"), off("Points"), epa("epa_o", "EPA", "play"), success("sr_o", "a team’s")] },
  defense: { label: "Defense", main: "def", cols: [epa("pass_d", "Pass", "dropback allowed"), epa("rush_d", "Run", "designed run allowed"), def("Points"), epa("epa_d", "EPA", "play allowed"), success("sr_d", "opponents'")] },
  identity: { label: "Styles", main: "power", cols: [kind("off_arch", "offense", "Offense"), kind("def_arch", "defense", "Defense"), power] },
};
Object.values(VIEWS).forEach((v) => v.cols.unshift(col("div", CFB ? "Conf" : "Division", "word", 0, CFB ? "Conference." : "Division.", { wide: true })));

// ---------------------------------------------------------------- which teams
// A level, a conference, or a division. Pages start with the whole NFL, and in college with the FBS, since each level is
// compared with its own average.
const USUAL = CFB ? "FBS" : "";
function confList() {
  const divs = (c) => [...new Set(RATINGS.teams.filter((t) => !c || t.conf === c).map((t) => t.div))].filter(Boolean).sort();
  return CFB ? [["FBS", "FBS"], ["FCS", "FCS"], ["all", "All of college"], ...["FBS", "FCS"].map((c) => ({ label: `${c} conferences`, opts: divs(c).map((x) => [`${c}:${x}`, x]) }))]
    : [["", "All teams"], ["AFC", "AFC"], ["NFC", "NFC"], { label: "Divisions", opts: divs().map((x) => [x, x]) }];
}
const confPick = (cur) => pick("conf", confList(), cur, CFB ? "Level or conference" : "Conference or division");
const confAsked = (params) => { const v = params.get("conf"); return confList().flatMap((o) => (Array.isArray(o) ? [o] : o.opts)).some((o) => o[0] === v) ? v : USUAL; };
const inPick = (t, conf) => conf === "all" || inConf(t, conf);
// who the picked teams are ranked against: everyone, or in college the teams at the same level
const peers = (list, conf) => (CFB && conf !== "all" ? list.filter((t) => t.conf === conf.slice(0, 3)) : list);
const forAddress = (conf) => (conf === USUAL ? "" : conf);

// ---------------------------------------------------------------- the page
// Playoffs has an address of its own, so its tab is a link, and from there the other tabs are too. The conference comes along.
const ORDER = ["ratings", "offense", "defense", "playoffs", "identity"];
const teamTabs = (cur, conf, order = ORDER) => tabs("view", order.map((v) => {
  if (v !== "playoffs" && cur !== "playoffs") return [v, VIEWS[v].label];
  const q = String(new URLSearchParams([["view", v === "ratings" || v === "playoffs" ? "" : v], ["conf", forAddress(conf)]].filter((x) => x[1])));
  return [v, v === "playoffs" ? "Playoffs" : VIEWS[v].label, (v === "playoffs" ? href(v) : href()) + (q ? `?${q}` : "")];
}), cur);
const teamRow = (t) => ({ id: t.slug, href: href("team", t.slug), team: t, name: t.team });

// aside: the list that stays open beside a team (shell.js). It has the phone's columns, and leaves the address alone.
async function viewTeams(args, params, aside = false) {
  await teams();
  const names = style();   // of the styles, which only the Identity tab shows
  const S = { view: VIEWS[params.get("view")] ? params.get("view") : "ratings", conf: confAsked(params), ...opened(params) };
  if (S.view === "identity") await names; else names.then(() => { if (S.view === "identity" && showing(page)) (aside ? drawSide : redraw)(); });
  const html = () => {
    const V = VIEWS[S.view], byPower = V.main === "power";
    return `${aside ? "" : `<h1 class="sr">Teams</h1>`}${teamTabs(S.view, S.conf, aside ? ORDER.filter((v) => VIEWS[v]) : ORDER)}
      ${table({ id: S.view, ...(aside && { slim: true, have: $("#side").clientWidth }), all: peers(RATINGS.teams, S.conf), rows: RATINGS.teams.filter((t) => inPick(t, S.conf)), cols: V.cols, main: V.main, state: S, first: confPick(S.conf), who: teamRow, rank: byPower ? (t) => t.rank : null, under: byPower ? moved("last week", RATINGS.teams.length) : null })}
      ${S.view === "identity" ? `<a class="then" href="${href("styles")}">What each style means${ICON.right}</a>` : ""}`;
  };
  const set = (f, how = "glide") => (v) => { f(v); S.drawn = 0; if (!aside) keep({ view: S.view === "ratings" ? "" : S.view, conf: forAddress(S.conf), sort: S.sort, flip: S.flip }); return how; };
  const page = { title: "Teams", html, after: () => settle(aside ? $("#side") : undefined), set: { conf: set((v) => { S.conf = v; }), sort: set((k) => sortBy(S, k, VIEWS[S.view].main)), view: set((v) => { S.view = v; S.sort = ""; S.flip = false; }, "fade") } };
  return page;
}

export { viewTeams, record, power, teamTabs, teamRow, confList, confPick, confAsked, inPick, peers, forAddress, USUAL };
