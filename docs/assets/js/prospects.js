// Prospects (college): players' chances in the NFL draft, and of playing regularly once they're there. A tap on one opens
// the past picks they're most like.

import { esc, isNum, fmt, sgn, pct, ord } from "./util.js";
import { href } from "./league.js";
import { get, teams, TEAMS, playerHref } from "./data.js";
import { ICON, tabs, pick, lead, percent, whole, sheet, say, curly, fitSides } from "./parts.js";
import { facts } from "./profile.js";
import { keep } from "./shell.js";
import { col, table, settle, sortBy, opened } from "./table.js";

const CLASS = { Fr: "Freshman", So: "Sophomore", Jr: "Junior", Sr: "Senior", Gr: "Graduate" }, YEARS = Object.keys(CLASS);
const POSITIONS = [["", "All positions"], ["QB", "Quarterbacks"], ["RB", "Running backs"], ["WR", "Receivers"], ["TE", "Tight ends"], ["DL", "Defensive line"], ["LB", "Linebackers"], ["DB", "Defensive backs"], ["ST", "Kickers and punters"]];
const SAY = { QB: "quarterback", RB: "running back", WR: "receiver", TE: "tight end", DL: "defensive lineman", EDGE: "edge rusher", DE: "defensive end", DT: "defensive tackle", LB: "linebacker", DB: "defensive back", CB: "cornerback", S: "safety", PK: "kicker", P: "punter" };
const posOf = (p) => (p.bio_pos === "PK" ? "K" : p.bio_pos || p.pos || "");
const inches = (h) => { const m = /^(\d+)'\s*(\d+)/.exec(h || ""); return m ? 12 * +m[1] + +m[2] : null; };
// the season's box score, as [what, number]
const STATS = {
  QB: [["pass_yds", "Pass yards"], ["pass_td", "TD"], ["pass_int", "INT"], ["rush_yds", "Rush yards"]], RB: [["rush_yds", "Rush yards"], ["rush_td", "TD"], ["rec", "Catches"], ["rec_yds", "Rec yards"]], WR: [["rec", "Catches"], ["rec_yds", "Yards"], ["rec_td", "TD"]], TE: [["rec", "Catches"], ["rec_yds", "Yards"], ["rec_td", "TD"]],
  DL: [["tackles", "Tackles"], ["tfl", "TFL", 1], ["sacks", "Sacks", 1], ["pd", "PD"]], LB: [["tackles", "Tackles"], ["tfl", "TFL", 1], ["sacks", "Sacks", 1], ["ints", "INT"]], DB: [["tackles", "Tackles"], ["pd", "PD"], ["ints", "INT"]], ST: [["tackles", "Tackles"]],
};
const season = (p) => (STATS[p.pos] || []).filter(([k]) => isNum((p.stats || {})[k])).map(([k, label, d = 0]) => [label, d ? fmt(p.stats[k], d) : Math.round(p.stats[k]).toLocaleString()]);

// ---------------------------------------------------------------- the columns
const odds = (k, label, what) => col(k, label, "%", 1, `Chance of ${what}.`);
const first = odds("p32", "1st round", "going in the first round"), drafted = odds("p300", "Drafted", "being drafted at all this spring"), pos = col("bio_pos", "Pos", "word", 0, "Position.", { val: posOf });
const board = col("board", "Board", 0, -1, "Our projected order for the draft, from stats alone. Offensive linemen have no individual stats, so they aren’t on it.", { val: (p) => (p.eligible === false ? null : p.board) });
const expert = col("espn", "Experts", 0, -1, "Where an expert big board has the player, for comparison. Our model doesn’t use it.");
const REGULAR = "Chance of being an NFL regular: a line in the box score in at least half the team’s games over the first four seasons, if the player leaves college after this one.";
const regular = col("p_success", "Regular", "%", 1, REGULAR), role = col("sh_main", "Role", "%", 1, "The player’s share of the team’s main job at that position: passing yards, carries, targets, sacks, tackles, or passes defended.");
const VIEWS = {
  draft: { label: "Draft", main: "p32", cols: [odds("p10", "Top 10", "going in the top 10"), odds("p100", "Top 100", "going in the top 100, which is about three rounds"), first, drafted, board, expert, regular, pos] },
  nfl: { label: "NFL success", main: "p_success", cols: [col("exp_g", "Games", 0, 1, "Expected NFL games with a line in the box score in the first four seasons."), drafted, regular, first, board, pos] },
  stats: { label: "Stats", main: "best_imp", cols: [role, col("g", "Games", 0, 0, "Games played."), col("best_imp", "Impact", 1, 1, "Points a game above a typical backup, in the player’s main role. Offense only.", { sign: true }), col("team_net", "Team", 1, 1, "Team strength: adjusted points a game, offense minus defense.", { sign: true }),
    col("line", "This season", "word", 0, "", { wide: true, val: (p) => season(p).map(([k, v]) => `${v} ${/^[A-Z]+$/.test(k) ? k : k.toLowerCase()}`).join(", ") }), pos, col("cls", "Class", 0, 0, "", { val: (p) => YEARS.indexOf(p.cls) + 1 || null, show: (p) => p.cls }), col("ht", "Height", 1, 0, "", { val: (p) => inches(p.ht), show: (p) => esc(p.ht) }), col("wt", "Weight", 0, 0)] },
};

// ---------------------------------------------------------------- one player
function one(d, p) {
  const out = p.eligible === false, name = SAY[p.bio_pos] || SAY[p.pos] || "";
  return `<div class="open"><div><div>${lead(TEAMS[p.team], { name: p.name, sub: esc([[CLASS[p.cls], name].filter(Boolean).join(" "), p.team].filter(Boolean).join(", ")), num: `${whole(out ? p.p_success : p.p32)}%`, cap: out ? "NFL regular" : "First-round pick" })}
    ${facts([...(out ? [["Eligible", p.elig_draft || "Later", "for the draft", "The first draft the player can enter: three years out of high school."]] : [["Top 10", pct(p.p10), "", "Chance of going in the top 10."], ["Top 100", pct(p.p100), "", "Chance of going in the top 100, which is about three rounds."], ["Drafted", pct(p.p300), "", "Chance of being drafted at all this spring."], ["Board", ord(p.board), isNum(p.espn) ? `Experts ${ord(p.espn)}` : "", "Our projected order for the draft, from stats alone."], ["NFL regular", pct(p.p_success), "", REGULAR]]),
      ["NFL games", fmt(p.exp_g, 0), "in 4 seasons", "Expected games with a line in the box score in the first four seasons."], ...(isNum(p.sh_main) ? [["Role", pct(p.sh_main), "share of the job", role.tip]] : []), ...(isNum(p.best_imp) ? [["Impact", sgn(p.best_imp, 1), "points a game", "Points a game above a typical backup, in the player’s main role."]] : [])])}
    <div class="line"><a class="link" href="${playerHref(p)}">Season by season ${ICON.right}</a></div></div></div>
    <div><section class="sec"><h2>This season</h2>${facts([["Games", fmt(p.g, 0)], ...season(p)])}</section>
    <section class="sec"><h2>Drafted look-alikes</h2>${(p.comps || []).length ? sheet(["", "Pick", "NFL games"], p.comps.map((c) => [`<b>${esc(curly(c.name))}</b><small>${esc(curly(c.team))}, ${c.season}</small>`, c.pick, isNum(c.nfl_g) ? `<b>${c.nfl_g}</b>` : "–"])) + `<p class="acc">Past picks at the position with the closest final college season. NFL games are from the first four seasons, for players who’ve had them.</p>` : `<p class="acc">Nobody in our records is close.</p>`}</section></div>`;
}

// ---------------------------------------------------------------- how the models work, and how they've done
function method(d) {
  const { draft: D, success: S } = d.backtest, n = (v) => v.toLocaleString(), ve = D.vs_espn, b = ve && ve.blend;
  // the best number in each row is heavier. low: less is better
  const test = (label, xs, dp, low) => { const top = (low ? Math.min : Math.max)(...xs.filter(isNum)); return [label, ...xs.map((x) => (!isNum(x) ? "–" : x === top ? `<b>${fmt(x, dp)}</b>` : fmt(x, dp)))]; };
  const part = (title, body, under = "") => `<section class="sec"><h2>${title}</h2><div class="prose">${body}</div>${under}</section>`;
  // does the model add anything to the expert board? The mix is chosen on earlier drafts only.
  const blend = !b ? "" : b.blend > b.espn ? ` A blend of the two boards (about ${percent(b.share)} model, with the mix chosen on earlier drafts) orders the picks at ${fmt(b.blend, 2)}, against ${fmt(b.espn, 2)} for the experts alone. It wins in ${b.wins} of ${b.drafts} drafts.`
    : ` Blending the two doesn’t help: by draft day, the expert board already reflects what the box scores show.`;
  return `<div class="two">
    ${part("The draft model", `<p>There are two stages, and each one averages two models. One is gradient boosting, which builds a model out of hundreds of small decision trees. The other is a ridge regression, a linear model with its weights pulled toward zero.</p>
      <p>The first stage gives each player the chance of being drafted that spring. The second, trained only on drafted players, predicts where the player goes. The inputs are position, size, years since high school, per-game production, shares of the team’s production, EPA per play against the defenses faced, last season, career totals, team and conference strength, and the school’s recent draft history.</p>
      <p>Age isn’t an input. Birth dates are mostly on file for players who turned pro, so they’d give away the answer. Players fewer than three years out of high school can’t be drafted. Box scores didn’t list every defender until 2024, so earlier totals come from season stat tables.</p>
      <p>The board orders players by the average of 262 ÷ pick, counting zero for going undrafted. That makes the first pick worth twice the second. Each draft from ${D.years[0]} to ${D.years[1]} was predicted from the season before, by a model trained only on earlier drafts.</p>`,
      sheet(["", "Model", "Baseline"], [test("Who gets drafted (AUC)", [D.model.auc_drafted, D.baseline.auc_drafted], 3), test("Who goes in the first round (AUC)", [D.model.auc_first, D.baseline.auc_first], 3), test("Order of the picks (Spearman)", [D.model.spearman_pick, D.baseline.spearman_pick], 2),
        test("First-rounders in our top 32", [D.model.first_round_hits, D.baseline.first_round_hits], 1), test("Players drafted from our top 32", [D.model.top32_drafted, D.baseline.top32_drafted], 1)])
      + `<p class="acc">AUC is the chance that a random drafted player ranks above a random undrafted one. Spearman measures how closely two orders match, up to 1. The baseline uses position, weight, seasons played, conference, and team strength.${
        ve ? ` On the ${n(ve.n)} drafted players an expert board ranked, the experts’ order matched the picks at ${fmt(ve.espn, 2)} and ours at ${fmt(ve.model, 2)}. That board is built after the combine, pro days, and interviews. Our model sees only box scores, months earlier.${isNum(D.agree_espn) ? ` The two orders match each other at ${fmt(D.agree_espn, 2)}.` : ""}${blend}` : ""}</p>`)}
    ${S ? part("The NFL model", `<p>The same mix of models, on the same inputs. It learns from each player’s last college season, so the numbers assume the player leaves after this one.</p>
      <p>An NFL regular shows up in the box score in ${S.success_g} or more regular-season games over the first ${S.window} seasons. Each class from ${S.years[0]} to ${S.years[1]} was predicted by a model trained only on classes whose ${S.window} seasons were already over.</p>`,
      sheet(["", "Model", "Baseline", "Draft slot"], [test("All players (log loss, lower is better)", [S.model.ll_all, S.baseline.ll_all, null], 4, true), test("All players (AUC)", [S.model.auc_all, S.baseline.auc_all, null], 3), test("Drafted players (AUC)", [S.model.auc_drafted, S.baseline.auc_drafted, S.draft_slot.auc_drafted], 3),
        test("Drafted players: games (Spearman)", [S.model.spearman_g_drafted, null, S.draft_slot.spearman_g_drafted], 2)])
      + `<p class="acc">${S.draft_slot.auc_drafted > S.model.auc_drafted ? "Draft position still predicts NFL careers better than college numbers do. Teams see workouts, medicals, and tape." : "The model ranks drafted players’ NFL careers about as well as draft position does."}${S.platt && S.platt.b <= 1 ? " The live numbers get a small correction from these tests." : ""}</p>`) : ""}
    ${part(`The ${D.last_draft.year} draft`, `<p>Our board after the ${D.last_draft.year - 1} season, from models trained only on earlier drafts, next to where players went and where the experts had them.</p>`, sheet(["Player", "1st round", "Pick", "Experts"], D.last_draft.board.map((r) => [`<span>${r.rank}. ${esc(curly(r.name))}</span><small>${esc(curly([r.pos, r.team].filter(Boolean).join(", ")))}</small>`, pct(r.p32), r.pick === null || r.pick === undefined ? "–" : r.pick <= 32 ? `<b>${r.pick}</b>` : r.pick, r.espn ?? "–"])))}
    <div>${part("Draft by draft", "<p>AUC is how well the model told who’d be drafted. The next three columns are how closely each board’s order matched the picks, up to 1. The last is how many of our top 32 went in the first round.</p>", sheet(["", "AUC", "Ours", "Baseline", "Experts", "Round 1"], (D.per_year || []).map((r) => [`<span>${r.draft}</span><small>${r.n_drafted} picks</small>`, fmt(r.auc, 3), fmt(r.spearman, 2), fmt(r.spearman_base, 2), isNum(r.spearman_espn) ? fmt(r.spearman_espn, 2) : "–", fmt(r.first_round_hits, 0)])))}
    ${part("By position", "<p>Stats say the most about running backs and receivers. Kickers and punters aside, they say the least about defensive backs, whose coverage doesn’t show up in a box score.</p>", sheet(["", "Drafted", "Order", "AUC"], Object.entries(D.by_pos || {}).map(([k, v]) => [(POSITIONS.find((x) => x[0] === k) || [0, k])[1], v.n, fmt(v.spearman, 2), fmt(v.auc_drafted, 3)])))}</div>
    ${S ? `${part("Chances against results", "<p>What the NFL model said, and what happened, for classes it hadn’t seen.</p>", sheet(["Chance", "Players", "We said", "Happened"], (S.calibration || []).map((c) => [`${Math.round(100 * c.lo)} to ${Math.round(100 * c.hi)}%`, n(c.n), pct(c.pred, 1), pct(c.obs, 1)])))}
    <div>${part("What the NFL model likes", "<p>Weights in its ridge half, for a player one standard deviation above average. A weight of 0.7 about doubles the odds.</p>", sheet(["", "Weight"], [...d.drivers.up.slice(0, 6), ...d.drivers.down.slice(0, 4).reverse()].map((x) => [esc(curly(x.f)), sgn(x.w, 2)])))}
    ${part("By draft slot", "<p>Drafted college players with four NFL seasons behind them.</p>", sheet(["Picks", "Players", "Regulars", "Median games"], Object.entries(d.by_slot || {}).map(([k, v]) => [k.replace("-", " to "), v.n, pct(v.success), fmt(v.median_g, 0)])))}</div>` : ""}
  </div>`;
}

// ---------------------------------------------------------------- the page
async function viewProspects(args, params) {
  const [d] = await Promise.all([get("prospects.json"), teams()]), P = d.players.slice().sort((a, b) => a.board - b.board), title = `${d.draft_year} NFL draft`;
  const p = P.find((x) => String(x.id) === params.get("player"));
  if (p) return { title: `${p.name}, ${title}`, html: () => one(d, p), after: fitSides };
  const read = (k, xs) => (xs.includes(params.get(k)) ? params.get(k) : ""), confs = [...new Set(P.map((x) => x.conf).filter(Boolean))].sort();
  const S = { view: params.get("view") === "method" ? "method" : read("view", Object.keys(VIEWS)) || "draft", pos: read("pos", POSITIONS.map((x) => x[0])), conf: read("conf", confs), class: read("class", YEARS), ...opened(params) };
  const list = () => {
    const V = VIEWS[S.view], all = P.filter((x) => !S.pos || x.pos === S.pos), rows = all.filter((x) => (!S.conf || x.conf === S.conf) && (!S.class || x.cls === S.class));
    // a player who can't be drafted yet shows the year they can be, where a rank would go
    const year = (x) => (x.eligible === false ? `<span${say(`Can be drafted in ${x.elig_draft || "a later year"}`)}>’${String(x.elig_draft || "").slice(2)}</span>` : null), place = new Map(all.filter((x) => x.eligible !== false).sort((a, b) => b.p32 - a.p32).map((x, i) => [x, i + 1]));
    return `<div class="filters" data-keep="filters">${pick("pos", POSITIONS, S.pos, "Position")}${pick("conf", [["", "All conferences"], ...confs.map((c) => [c, c])], S.conf, "Conference")}${pick("class", [["", "All classes"], ["Fr", "Freshmen"], ["So", "Sophomores"], ["Jr", "Juniors"], ["Sr", "Seniors"], ["Gr", "Graduates"]].filter((x) => !x[0] || P.some((y) => y.cls === x[0])), S.class, "Class")}</div>
      ${table({ id: S.view, all, rows, cols: V.cols, main: V.main, state: S, least: 136, first: `<b>${rows.length} ${rows.length === 1 ? "player" : "players"}</b>`, who: (x) => ({ id: x.id, href: `${href("prospects")}?player=${x.id}`, team: TEAMS[x.team], name: x.name }), rank: S.view === "draft" ? (x) => year(x) || place.get(x) : null, empty: `<p class="none">No prospects match.</p>` })}`;
  };
  const set = (f, how = "glide") => (v) => { f(v); S.drawn = 0; keep({ view: S.view === "draft" ? "" : S.view, pos: S.pos, conf: S.conf, class: S.class, sort: S.sort, flip: S.flip }); return how; };
  return {
    title: `${title} prospects`, after: settle,
    html: () => `<h1 class="sr">${esc(title)} prospects</h1>${tabs("view", [...Object.entries(VIEWS).map(([k, v]) => [k, v.label]), ...(d.backtest ? [["method", "Method"]] : [])], S.view)}${S.view === "method" ? method(d) : list()}`,
    set: { view: set((v) => { S.view = v; S.sort = ""; S.flip = false; }, "fade"), pos: set((v) => { S.pos = v; }), conf: set((v) => { S.conf = v; }), class: set((v) => { S.class = v; }), sort: set((k) => sortBy(S, k, VIEWS[S.view].main)) },
  };
}

export { viewProspects };
