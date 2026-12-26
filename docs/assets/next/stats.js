// What each position is measured by: the columns of its tab on Players, and the numbers on a player's own page.

import { esc, isNum } from "../js/util.js";
import { CFB } from "../js/league.js";
import { money, deal } from "../js/contracts.js";
import { col } from "./table.js";

const AVG = `compared with what an average ${CFB ? "team at the same level (FBS or FCS)" : "offense"} gets from the same defenses`;
const n = (k, label, tip, up = 0, d = 0) => col(k, label, d, up, tip), signed = (k, label, d, tip) => col(k, label, d, 1, tip, { sign: true });
const WPA = "Win probability added: how many wins the player’s plays and snaps were worth this season, compared with an average player at the position. +1.00 is one win. A small sample is pulled toward average.";
const wpa = CFB ? [] : [signed("wpa", "WPA", 2, WPA)];
// The numbers every ball carrier, thrower, and catcher has. k is the role in the data, play its word for one play.
const role = (k, play) => ({
  impact: signed(`${k}_imp`, "Impact", 2, `Points a game the player adds over a typical backup: how far the player’s Value is above a backup’s, times ${play}s a game.`),
  value: signed(`${k}_val`, "Value", 3, `Expected points added (EPA) per ${play}, ${AVG}. 0 is average. Until the player has enough ${play}s, it’s pulled toward a little below average.`),
  rate: signed(`${k}_pp`, `EPA/${{ dropback: "db", target: "tgt" }[play] || play}`, 2, `Expected points added per ${play}, as is: the opponents aren’t taken out, and small samples aren’t pulled toward average.`),
  total: signed(`${k}_epa`, "EPA", 1, `Total expected points added on the player’s ${play}s.`),
});
const QB = role("db", "dropback"), RUN = role("rush", "run"), CATCH = role("tgt", "target"), games = n("g", "Games", "Games played.");
const catches = (more) => [n("rec_yds", "Yards", "Receiving yards.", 1), ...wpa, CATCH.impact, n("rec_td", "TD", "Touchdown catches.", 1), n("rec", "Catches", "Passes caught.", 1), n("tgt_n", "Targets", "Passes thrown to the player."), CATCH.value, CATCH.rate, CATCH.total, games, ...more];
const DEF = {
  impact: signed("def_imp", "Impact", 2, "The player’s Value minus what a below-average regular at the same position makes, in points a game."),
  value: signed("def_val", "Value", 2, "Points a game from the plays the player is credited with: sacks, interceptions, forced fumbles, pass breakups, quarterback hits, and a quarter credit for tackles that stop a play. Until the player has enough games, it’s pulled toward a below-average regular."),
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
const contract = (T) => { const lead = T.cols.find((c) => c.k === T.main); return T.main.endsWith("_imp") ? { main: "k_score", cols: [pay, years, DEAL, n("pay_rk", "Pay rank", "Where the salary ranks at the position.", -1), n("imp_rk", "Play rank", "Where this season’s Impact ranks at the position.", -1), lead, ...wpa] } : { main: "apy", cols: [years, lead, pay] }; };
const tabOf = (pos) => Object.keys(TABS).find((k) => TABS[k].pos.includes(pos));
// enough plays for a steady number, in the regular season or the playoffs
const enough = (T, p, post) => (!T.cut || (p[T.cut[0]] || 0) >= T.cut[post ? 2 : 1]) && (!T.some || T.some(p));
// Raw EPA per play in each role, next to Value (which is against average, and shrunk). The same goes for the playoffs.
function rates(players) {
  for (const p of players.flatMap((x) => (x.post ? [x, x.post] : [x]))) {
    for (const r of ["db", "rush", "tgt"]) if (p[`${r}_n`] > 0 && isNum(p[`${r}_epa`])) p[`${r}_pp`] = p[`${r}_epa`] / p[`${r}_n`];
    if (p.punts > 0 && isNum(p.punt_yds)) p.punt_avg = p.punt_yds / p.punts;
  }
  return players;
}
// in the playoffs, Value starts from the player's own regular season instead of a backup's
const inPost = (tip) => tip.replace(/Until the player has enough [^.]*\./, "It starts from the player’s regular-season Value, so a few games only move it so far.").replace("this season", "in these playoffs");

export { TABS, contract, tabOf, enough, rates, inPost };
