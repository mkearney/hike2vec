// Players: everyone who plays, with a tab for each position. The menus under the tabs pick the numbers and narrow the list,
// and the address remembers them all.

import { esc, isNum, slugify } from "../js/util.js";
import { CFB, href } from "../js/league.js";
import { get, teams, TEAMS, RATINGS, inConf } from "../js/data.js";
import { money, deal } from "../js/contracts.js";
import { tabs, pick } from "./parts.js";
import { keep } from "./shell.js";
import { confList, confAsked, inPick, forAddress, USUAL } from "./teams.js";
import { col, table, settle, sortBy, opened } from "./table.js";

const playerHref = (p) => href("player", slugify(p.team), p.id);

// ---------------------------------------------------------------- the columns
const AVG = `compared with what an average ${CFB ? "team at the same level (FBS or FCS)" : "offense"} gets from the same defenses`;
const n = (k, label, tip, up = 0, d = 0) => col(k, label, d, up, tip), signed = (k, label, d, tip) => col(k, label, d, 1, tip, { sign: true });
const WPA = "Win probability added: how many wins the player's plays and snaps were worth this season, compared with an average player at the position. +1.00 is one win. A small sample is pulled toward average.";
const wpa = CFB ? [] : [signed("wpa", "WPA", 2, WPA)];
// The numbers every ball carrier, thrower, and catcher has. k is the role in the data, play its word for one play.
const role = (k, play) => ({
  impact: signed(`${k}_imp`, "Impact", 2, `Points a game the player adds over a typical backup: how far the player's Value is above a backup's, times ${play}s a game.`),
  value: signed(`${k}_val`, "Value", 3, `Expected points added (EPA) per ${play}, ${AVG}. 0 is average. Until the player has enough ${play}s, it's pulled toward a little below average.`),
  rate: signed(`${k}_pp`, `EPA/${{ dropback: "db", target: "tgt" }[play] || play}`, 2, `Expected points added per ${play}, as is: the opponents aren't taken out, and small samples aren't pulled toward average.`),
  total: signed(`${k}_epa`, "EPA", 1, `Total expected points added on the player's ${play}s.`),
});
const QB = role("db", "dropback"), RUN = role("rush", "run"), CATCH = role("tgt", "target"), games = n("g", "Games", "Games played.");
const catches = (more) => [n("rec_yds", "Yards", "Receiving yards.", 1), ...wpa, CATCH.impact, n("rec_td", "TD", "Touchdown catches.", 1), n("rec", "Catches", "Passes caught.", 1), n("tgt_n", "Targets", "Passes thrown to the player."), CATCH.value, CATCH.rate, CATCH.total, games, ...more];
const DEF = {
  impact: signed("def_imp", "Impact", 2, "The player's Value minus what a below-average regular at the same position makes, in points a game."),
  value: signed("def_val", "Value", 2, "Points a game from the plays the player is credited with: sacks, interceptions, forced fumbles, pass breakups, quarterback hits, and a quarter credit for tackles that stop a play. Until the player has enough games, it's pulled toward a below-average regular."),
  total: signed("def_epa", "EPA", 1, "Total points credited for the plays the player made."), sacks: n("sacks", "Sacks", "Sacks.", 1, 1), tackles: n("tackles", "Tackles", "Tackles.", 1), tfl: n("tfl", "TFL", "Tackles for loss: stops behind the line of scrimmage.", 1),
  hits: n("qb_hits", "QB hits", "Hits on the quarterback while throwing.", 1), pd: n("pd", "PD", "Passes defended: breakups and interceptions.", 1), ints: n("ints", "INT", "Interceptions.", 1), td: n("def_td", "TD", "Defensive touchdowns.", 1),
};
const pos = col("pos", "Pos", "word", 0, "Position.", { show: (p) => esc(p.pos === "PK" ? "K" : p.pos) });
// a defender's columns, with the plays that position makes most often first
const defense = (...first) => { const all = ["sacks", "tackles", "tfl", "hits", "pd", "ints", "td"]; return [DEF[first[0]], ...wpa, DEF.impact, ...first.slice(1).map((k) => DEF[k]), ...all.filter((k) => !first.includes(k)).map((k) => DEF[k]), DEF.value, DEF.total, games, pos]; };
// Each tab: its positions, and the least of one thing a player needs for a steady number, [field, in the regular season, in
// the playoffs, its name].
const TABS = {
  QB: { pos: ["QB"], cut: ["db_n", 40, 10, "dropbacks"], main: "db_imp", cols: [n("pass_yds", "Yards", "Passing yards.", 1), ...wpa, QB.impact, n("pass_td", "TD", "Touchdown passes.", 1), n("pass_int", "INT", "Interceptions thrown.", -1), QB.value, QB.rate, QB.total, n("db_n", "Dropbacks", "Pass plays: throws, sacks, and scrambles."),
    n("pass_cmp", "Comp", "Completions."), n("pass_att", "Att", "Pass attempts."), n("sacked", "Sacks", "Times sacked.", -1), n("rush_yds", "Rush yds", "Rushing yards.", 1), games] },
  RB: { pos: ["RB", "FB"], cut: ["rush_n", 25, 5, "runs"], main: "rush_imp", cols: [n("rush_yds", "Yards", "Rushing yards.", 1), ...wpa, RUN.impact, n("rush_td", "TD", "Rushing touchdowns.", 1), n("rush_n", "Runs", "Designed runs the player carried. Quarterback scrambles count as dropbacks instead."), RUN.value, RUN.rate, n("tgt_n", "Targets", "Passes thrown to the player."),
    n("rec_yds", "Rec yds", "Receiving yards.", 1), signed("tgt_val", "Rec value", 3, `Expected points added per target, ${AVG}.`), n("fum_lost", "Fumbles", "Fumbles lost.", -1), games, pos] },
  WR: { pos: ["WR"], cut: ["tgt_n", 15, 3, "targets"], main: "tgt_imp", cols: catches([]) },
  TE: { pos: ["TE"], cut: ["tgt_n", 15, 3, "targets"], main: "tgt_imp", cols: catches([]) },
  ...(CFB ? {} : { OL: { pos: ["OT", "T", "G", "OG", "C", "OL"], cut: ["snaps", 200, 20, "snaps"], main: "wpa", cols: [n("snaps", "Snaps", "Snaps played on offense, defense, and special teams."), games, ...wpa, pos], kinds: [["", "All linemen"], ["T", "Tackles"], ["G", "Guards"], ["C", "Centers"]] } }),   // college linemen have no numbers
  DL: { pos: ["DE", "DT", "NT", "DL", "EDGE"], cut: ["def_g", 3, 1, "games on defense"], main: "def_imp", cols: defense("sacks", "tackles", "tfl", "hits") },
  LB: { pos: ["LB", "OLB", "ILB", "MLB", "DEF"], cut: ["def_g", 3, 1, "games on defense"], main: "def_imp", cols: defense("tackles", "sacks", "tfl") },
  DB: { pos: ["CB", "S", "SS", "FS", "DB", "SAF", "NB"], cut: ["def_g", 3, 1, "games on defense"], main: "def_imp", cols: defense("pd", "ints", "tackles") },
  K: { pos: ["K", "PK"], some: (p) => (p.fga || 0) + (p.xpa || 0) > 0, main: CFB ? "fgm" : "wpa", cols: [n("fga", "FGA", "Field goals attempted."), n("fgm", "FGM", "Field goals made.", 1), ...wpa, n("xpm", "XPM", "Extra points made.", 1), n("xpa", "XPA", "Extra points attempted."), games] },
  ...(CFB ? {} : { P: { pos: ["P"], some: (p) => p.punts > 0, main: "wpa", cols: [n("punts", "Punts", "Punts."), n("punt_avg", "Average", "Yards a punt.", 1, 1), ...wpa, games] } }),
};
// Contracts (NFL): what the player makes, and Impact this season ranked against pay
const pay = n("apy", "Per year", "Average salary a year over the whole contract.", 1), years = n("yrs", "Years", "Seasons left on the contract, counting this one.");
pay.show = (p) => money(p.apy);
const DEAL = col("k_score", "Deal", 0, 1, "Impact this season ranked against pay, among players at the same position. Paid like the 5th best and playing like the 5th best is Fair.", { show: (p) => deal(p.k_score)[1].replace(" deal", ""), mid: 14 });
const contract = (T) => { const lead = T.cols.find((c) => c.k === T.main); return T.main.endsWith("_imp") ? { main: "k_score", cols: [pay, years, DEAL, n("pay_rk", "Pay rank", "Where the salary ranks at the position.", -1), n("imp_rk", "Play rank", "Where this season's Impact ranks at the position.", -1), lead, ...wpa] } : { main: "apy", cols: [years, lead, pay] }; };

// ---------------------------------------------------------------- the page
const kindOf = (p) => ({ OT: "T", T: "T", G: "G", OG: "G", C: "C" }[p.pos] || "");
const WHO = ["id", "name", "team", "pos"];
async function viewPlayers(args, params) {
  const [d] = await Promise.all([get("players.json"), teams()]), P = d.players.filter((p) => p.name.trim() !== "Team");
  // raw EPA per play in each role, next to Value (which is against average, and shrunk)
  for (const p of P.flatMap((x) => (x.post ? [x, x.post] : [x]))) {
    for (const r of ["db", "rush", "tgt"]) if (p[`${r}_n`] > 0 && isNum(p[`${r}_epa`])) p[`${r}_pp`] = p[`${r}_epa`] / p[`${r}_n`];
    if (p.punts > 0 && isNum(p.punt_yds)) p.punt_avg = p.punt_yds / p.punts;
  }
  // the regular season, or the playoffs once anyone has been in them, with the same numbers
  const parts = { "": P.filter((p) => p.g > 0 || !p.post), post: P.filter((p) => p.post).map((p) => ({ ...Object.fromEntries(WHO.map((k) => [k, p[k]])), ...p.post })) };
  // The list starts with players who have enough plays for a steady number. A team's list is its whole roster.
  const usual = () => ({ min: S.team ? "0" : "1", games: "0" }), read = (k, ok) => { const v = params.get(k) || ""; return ok(v) ? v : ""; };
  const S = { pos: read("pos", (v) => TABS[v]) || "QB", view: read("view", (v) => v === "contracts" && !CFB), conf: confAsked(params), team: read("team", (v) => TEAMS[v]), kind: read("kind", (v) => /^[TGC]$/.test(v)), phase: read("phase", (v) => parts[v] && parts[v].length), ...opened(params) };
  if (S.team && !params.has("conf")) S.conf = CFB ? TEAMS[S.team].conf : "";
  Object.assign(S, usual(), Object.fromEntries(["min", "games"].filter((k) => /^\d+$/.test(params.get(k) || "")).map((k) => [k, params.get(k)])));
  const own = () => { const u = usual(); return { pos: S.pos === "QB" ? "" : S.pos, view: S.view, conf: S.team ? "" : forAddress(S.conf), team: S.team, kind: S.kind, min: S.min === u.min ? "" : S.min, games: S.games === u.games ? "" : S.games, phase: S.phase }; };

  const now = () => { const T = TABS[S.pos]; return S.view ? contract(T) : T; };
  const html = () => {
    const T = TABS[S.pos], V = now(), post = S.phase && !S.view, pool = parts[post ? "post" : ""], most = Math.max(0, ...pool.map((p) => p.g || 0)), least = T.cut ? T.cut[post ? 2 : 1] : 0;
    const all = pool.filter((p) => T.pos.includes(p.pos) && (S.min === "0" || !T.cut || (p[T.cut[0]] || 0) >= least) && (!T.some || T.some(p)) && (p.g || 0) >= S.games && (!T.kinds || !S.kind || kindOf(p) === S.kind)
      && (!S.view || isNum(p.apy)) && (!CFB || S.conf === "all" || (TEAMS[p.team] || {}).conf === S.conf.slice(0, 3)));
    const rows = all.filter((p) => (S.team ? p.team === S.team : inPick(TEAMS[p.team] || {}, S.conf)));
    const cols = post ? V.cols.map((c) => ({ ...c, tip: c.tip.replace(/Until the player has enough [^.]*\./, "It starts from the player's regular-season Value, so a few games only move it so far.").replace("this season", "in these playoffs") })) : V.cols;
    const names = RATINGS.teams.filter((t) => (S.conf === "all" ? true : S.team && !CFB ? true : inConf(t, S.team ? S.conf.slice(0, 3) : S.conf))).map((t) => t.team).sort();
    const who = [...confList().map((o) => (Array.isArray(o) ? [`c:${o[0]}`, o[1]] : { label: o.label, opts: o.opts.map(([v, l]) => [`c:${v}`, l]) })), { label: "Teams", opts: names.map((x) => [`t:${x}`, x]) }];
    const count = [0, 2, 4, 6, 8, 10, 12, 14, 16].filter((g) => g <= Math.max(most, S.games)).map((g) => [String(g), g ? `${g}+ games` : "Any games"]);
    const u = usual(), off = S.team || S.conf !== USUAL || S.kind || S.min !== u.min || S.games !== u.games;
    return `<h1 class="sr">${esc(S.team)} Players</h1>${tabs("pos", Object.keys(TABS).map((k) => [k, k]), S.pos)}
      <div class="filters" data-keep="filters">${pick("who", who, S.team ? `t:${S.team}` : `c:${S.conf}`, "Team, conference, or division")}${CFB ? "" : pick("view", [["", "Stats"], ["contracts", "Contracts"]], S.view, "Numbers to show")}${T.kinds ? pick("kind", T.kinds, S.kind, "Position") : ""}${
        least > 1 ? pick("min", [["1", `${least}+ ${T.cut[3]}`], ["0", `Any ${T.cut[3]}`]], S.min, "Least plays") : ""}${pick("games", count, S.games, "Games played")}${parts.post.length && !S.view ? pick("phase", [["", "Regular season"], ["post", "Playoffs"]], S.phase, "Part of the season") : ""}${off ? `<button class="link" data-set="reset" data-v="">Reset</button>` : ""}</div>
      ${table({ id: `${S.pos}${S.view}`, all, rows, cols, main: V.main, state: S, least: 142, first: `<b>${rows.length.toLocaleString()} ${rows.length === 1 ? "player" : "players"}</b>`,
        who: (p) => ({ id: p.id, href: playerHref(p), team: TEAMS[p.team], name: p.name }), empty: `<p class="none">No players match.</p>` })}`;
  };
  // every choice goes in the address, and all but the sort start the list over
  const set = (f, how = "glide") => (v) => { f(v); S.drawn = 0; keep({ ...own(), sort: S.sort, flip: S.flip }); return how; };
  const unsort = () => { S.sort = ""; S.flip = false; };
  return {
    title: S.team ? `${S.team} players` : "Players", html, after: settle,
    set: {
      pos: set((v) => { S.pos = v; S.kind = ""; unsort(); }, "fade"), view: set((v) => { S.view = v; unsort(); }, "fade"), kind: set((v) => { S.kind = v; }), min: set((v) => { S.min = v; }), games: set((v) => { S.games = v; }),
      phase: set((v) => { S.phase = v; S.games = "0"; }, "fade"), sort: set((k) => sortBy(S, k, now().main)),
      who: set((v) => { if (v.startsWith("t:")) { S.team = v.slice(2); if (CFB) S.conf = TEAMS[S.team].conf; else S.conf = ""; } else { S.team = ""; S.conf = v.slice(2); } Object.assign(S, usual()); }),
      reset: set(() => { Object.assign(S, { conf: USUAL, team: "", kind: "" }); Object.assign(S, usual()); }),
    },
  };
}

export { viewPlayers, playerHref };
