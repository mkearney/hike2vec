// A player's own page: Impact on the team's colors, where the player ranks at the position, the contract, and every season.

import { esc, isNum, fmt, sgn, ord, slugify } from "../js/util.js";
import { CFB, href } from "../js/league.js";
import { get, teams, TEAMS } from "../js/data.js";
import { money, deal } from "../js/contracts.js";
import { field } from "../js/field.js";
import { teamVars, css, TRAIL } from "./colors.js";
import { ICON, lead, words, strip, hurt } from "./parts.js";
import { facts, ledger, slides } from "./profile.js";
import { textOf } from "./table.js";
import { keep } from "./shell.js";
import { TABS, tabOf, enough, rates, inPost } from "./stats.js";

const playerHref = (p) => href("player", slugify(p.team), p.id);

// ---------------------------------------------------------------- words
// what each tab's players are called, and the plain numbers that start their pages
const GROUP = { QB: ["quarterbacks", "pass_yds", "pass_td", "pass_int"], RB: ["running backs", "rush_yds", "rush_td", "rec_yds"], WR: ["receivers", "rec_yds", "rec_td", "rec"], TE: ["tight ends", "rec_yds", "rec_td", "rec"], OL: ["linemen", "snaps"],
  DL: ["defensive linemen", "sacks", "tackles", "tfl"], LB: ["linebackers", "tackles", "sacks", "tfl"], DB: ["defensive backs", "pd", "ints", "tackles"], K: ["kickers", "fgm", "fga", "xpm"], P: ["punters", "punts", "punt_avg"] };
const JOB = { QB: "quarterback", RB: "running back", FB: "fullback", WR: "receiver", TE: "tight end", OT: "tackle", T: "tackle", G: "guard", OG: "guard", C: "center", OL: "offensive lineman", DE: "defensive end", DT: "defensive tackle", NT: "nose tackle", DL: "defensive lineman", EDGE: "edge rusher",
  LB: "linebacker", OLB: "linebacker", ILB: "linebacker", MLB: "linebacker", CB: "cornerback", S: "safety", SS: "safety", FS: "safety", SAF: "safety", NB: "cornerback", DB: "defensive back", K: "kicker", PK: "kicker", P: "punter", LS: "long snapper" };
const CLASS = ["", "freshman", "sophomore", "junior", "senior"];
// the columns' short names, spelled out where there's room
const LONG = { db_pp: "EPA a dropback", rush_pp: "EPA a run", tgt_pp: "EPA a target", db_epa: "Total EPA", tgt_epa: "Total EPA", def_epa: "Total EPA", tgt_val: "Value", sacked: "Times sacked", rush_yds: "Rushing yards", rec_yds: "Receiving yards", fum_lost: "Fumbles lost", tfl: "Tackles for loss",
  qb_hits: "Quarterback hits", pd: "Passes defended", ints: "Interceptions", def_td: "Touchdowns", tgt_n: "Targets", fgm: "Field goals made", xpm: "Extra points made", punt_avg: "Yards a punt" };

// ---------------------------------------------------------------- every season
// The three kinds of plays: [the table's name, its plays]. A player's tables run from the most plays to the fewest.
const ROLE = { db: ["Passing", "Dropbacks"], rush: ["Rushing", "Runs"], tgt: ["Receiving", "Targets"] };
// [field, name, digits, whether it counts from zero]
const BOX = [["Passing", [["pass_cmp", "Comp", 0], ["pass_att", "Att", 0], ["pass_yds", "Yards", 0], ["pass_td", "TD", 0], ["pass_int", "INT", 0], ["sacked", "Sacks", 0]]], ["Rushing", [["rush_att", "Att", 0], ["rush_yds", "Yards", 0], ["rush_td", "TD", 0]]],
  ["Receiving", [["targets", "Targets", 0], ["rec", "Catches", 0], ["rec_yds", "Yards", 0], ["rec_td", "TD", 0]]], ["Defense", [["tackles", "Tackles", 0], ["sacks", "Sacks", 1], ["tfl", "TFL", 0], ["ints", "INT", 0], ["pd", "PD", 0]]], ["Kicking", [["fgm", "FGM", 0], ["fga", "FGA", 0]]]];
const TIPS = { ...Object.fromEntries(Object.values(TABS).flatMap((T) => T.cols.map((c) => [c.k, c.tip.replace(" this season", "")]))), snaps: "Snaps played on offense, defense, and special teams.", def_g: "Games whose play-by-play names the tacklers.", rush_att: "Rushing attempts.", targets: "Passes thrown to the player." };
const WPA = ["wpa", "WPA", 2, 1];
function tables(rows, total, post, roles) {
  const has = (k) => rows.some((r) => isNum(r[k])), show = ([k, , d, sign], r) => textOf({ k, d, sign }, r);
  const block = (title, cols) => {
    const cs = cols.filter(([k]) => has(k)), mine = rows.filter((r) => cs.some(([k]) => isNum(r[k])));
    if (!cs.length) return "";
    const line = (r) => ({ season: r.season, t: TEAMS[r.team], name: r.team || "", href: TEAMS[r.team] ? href("team", slugify(r.team)) : "", cells: [r.g, ...cs.map((c) => show(c, r))] });
    return ledger([["Games", "Games played."], ...cs.map(([k, label]) => [label, post ? inPost(TIPS[k] || "") : TIPS[k]])], mine.slice().reverse().map(line), total && mine.length > 1 ? [total.g, ...cs.map((c) => (isNum(total[c[0]]) ? show(c, total) : ""))] : null, title);
  };
  // WPA covers everything the player does, so it's in the first table only, or its own table for a lineman
  const graded = rows.some((r) => isNum(r.def_g) && r.def_g !== r.g) ? [["def_g", "Graded", 0]] : [], D = has("def_val"), mine = roles.filter((k) => has(`${k}_n`));
  const value = (k, first) => block(`${ROLE[k][0]} value`, [[`${k}_n`, ROLE[k][1], 0], [`${k}_val`, "Value", 3, 1], [`${k}_imp`, "Impact", 2, 1], ...(first ? [WPA] : [])]);
  const all = D || mine.length ? `${D ? block("Defensive value", [...graded, ["def_val", "Value", 2, 1], ["def_imp", "Impact", 2, 1], WPA, ["def_epa", "EPA", 1, 1]]) : ""}${mine.map((k, i) => value(k, !D && !i)).join("")}` : block("", [["snaps", "Snaps", 0], WPA]);
  const box = BOX.map(([title, cols]) => block(title, cols)).join("");
  return `${all}${box ? `<details class="fold" data-keep="box"><summary><span><b>Box scores</b></span>${ICON.down}</summary>${box}</details>` : ""}`;
}

// ---------------------------------------------------------------- the page
async function viewPlayer([slug, id], params) {
  const [every, file] = await Promise.all([get("players.json"), get(`players/${slug}.json`, true), teams()]), cur = every.players.find((x) => x.id === id), on = file && file.players[id];
  if (!cur && !on) return { title: "Player not found", html: () => `<h1 class="sr">Player not found</h1><p class="none">There’s no player at this address. <a class="link" href="${href("players")}">All players</a></p>` };
  rates(every.players);
  const p = { ...cur, career: [], ...on }, now = cur || {}, team = on ? file.team : cur.team, t = TEAMS[team], tab = tabOf(p.pos), T = tab ? TABS[tab] : { cols: [], pos: [] }, [noun, ...plain] = GROUP[tab] || [""];
  const S = { phase: params.get("phase") === "post" && p.post ? "post" : "" };

  // who the player is ranked against: everyone with enough plays at the position, and in college at the same level
  const level = (x) => (CFB ? (TEAMS[x.team] || {}).conf : ""), pool = every.players.filter((x) => T.pos.includes(x.pos) && enough(T, x) && level(x) === level(now)), ranked = pool.includes(now), who = `${CFB ? `${level(now)} ` : ""}${noun}`;
  // The data leaves out a count of nothing (a lineman without a sack), and a rate for a player who never had the play.
  const place = (k, up = 1) => {
    const none = /_(imp|val|pp|epa)$|^wpa$/.test(k) ? null : 0, xs = pool.map((x) => x[k] ?? none).filter(isNum), at = 1 + xs.filter((v) => up * (v - now[k]) > 0).length;
    return { at, n: xs.length, p: xs.length > 1 ? 1 - (at - 1) / (xs.length - 1) : 1 };   // p: how far up the list that is
  };
  // A role with a handful of career plays (a running back's trick-play pass) doesn't count, unless it's all a skill player
  // has. A lineman's or defender's stray carry never does when there's a WPA to show instead.
  const rows = [...p.career, ...(p.post || [])], sum = (k) => (p.total && p.total[k]) || p.career.reduce((a, r) => a + (r[k] || 0), 0), skill = ["QB", "RB", "FB", "WR", "TE"].includes(p.pos) || !rows.some((r) => isNum(r.wpa));
  const roles = Object.keys(ROLE).filter((k) => rows.some((r) => isNum(r[`${k}_n`]))).sort((a, b) => sum(`${b}_n`) - sum(`${a}_n`)).filter((k, i) => (!i && skill) || sum(`${k}_n`) >= 20);

  // The big number is the one the position is judged by, or whatever the player has. Without one this season, it's the
  // latest season's, and a player we have no numbers for shows a jersey number.
  const MAIN = [T.main, "db_imp", "rush_imp", "tgt_imp", "def_imp", "wpa"], best = (r) => MAIN.find((k) => k && isNum(r[k])), past = p.career.slice().reverse(), last = past.find((r) => T.main && isNum(r[T.main])) || past.find(best), from = best(now) ? now : last, main = from && best(from);
  const label = main && (main === "wpa" ? "WPA" : main.endsWith("_imp") ? "Impact" : LONG[main]), big = !main ? (p.jersey ? `#${esc(p.jersey)}` : "–") : main === "fgm" ? fmt(from[main], 0) : sgn(from[main], 2);
  const some = (n, what) => `${n} ${n === 1 ? what.replace(/s$/, "") : what}`, plays = T.cut && !/games/.test(T.cut[3]) && now[T.cut[0]], r = ranked && main && place(main);
  const cap = !main ? (now.g ? some(now.g, "games") : "No numbers yet") : from !== now ? `${label} in ${last.season}` : r ? `${label}, ${ord(r.at)} of ${r.n}` : `${label}, ${plays ? `on ${some(plays, T.cut[3])}` : `in ${some(now.g, "games")}`}`;

  const byKey = (k) => T.cols.find((c) => c.k === k), at = (c) => (ranked && c.up > 0 ? ord(place(c.k).at) : ""), of = (made, tried) => `${now[made] || 0}/${now[tried] || 0}`;
  const kicks = [now.fga && ["Field goals", of("fgm", "fga"), at(byKey("fgm")), "Made and attempted, and the rank in field goals made."], now.xpa && ["Extra points", of("xpm", "xpa"), at(byKey("xpm")), "Made and attempted, and the rank in extra points made."]];
  const four = [...(tab === "K" ? kicks.filter(Boolean) : plain.map(byKey).filter((c) => c && isNum(now[c.k])).map((c) => [c.label, textOf(c, now), at(c), c.tip])), ...(now.g ? [["Games", now.g, "", "Games played."]] : [])];
  const row = (k, name, text, tip, up = 1) => { const x = place(k, up); return strip(name, field(10, 11 + 98 * x.p, "one"), ord(x.at), tip, text); };
  const ranks = () => {
    const cs = T.cols.filter((c) => c.up && !plain.includes(c.k) && isNum(now[c.k]) && !(from === now && c.k === main)), lead = [T.main, "wpa"].map((k) => cs.find((c) => c.k === k)).filter((c, i, xs) => c && xs.indexOf(c) === i);
    const other = roles.filter((k) => `${k}_imp` !== T.main && Math.abs(now[`${k}_imp`]) >= 0.005).map((k) => row(`${k}_imp`, `${ROLE[k][0]} impact`, sgn(now[`${k}_imp`], 2), `Points a game over a typical backup, from ${ROLE[k][1].toLowerCase()} alone.`));
    return [...lead.map((c) => row(c.k, LONG[c.k] || c.label, textOf(c, now), c.tip, c.up)), ...other, ...cs.filter((c) => !lead.includes(c)).map((c) => row(c.k, c.k === "tgt_val" && tab === "RB" ? "Receiving value" : LONG[c.k] || c.label, textOf(c, now), c.tip, c.up))].join("");
  };

  const kd = isNum(now.k_score) ? deal(now.k_score) : null, height = String(p.height || "").replace(/' /, "'");
  const pay = isNum(now.apy) ? [["Pay", `${money(now.apy)} a year`, isNum(now.yrs) ? `${now.yrs} ${now.yrs === 1 ? "season" : "seasons"} left` : "", "Average salary a year over the whole contract, and the seasons left on it, counting this one."],
    kd && ["Deal", kd[1], `paid ${ord(now.pay_rk)}, plays ${ord(now.imp_rk)} of ${now.grp_n}`, "Impact this season ranked against pay, among players at the same position. Paid like the 5th best and playing like the 5th best is Fair."]] : [];
  const bio = [isNum(p.age) && ["Age", p.age], height && ["Height", esc(height)], p.weight && ["Weight", esc(p.weight.replace(/ ?lbs/, ""))], !CFB && isNum(p.exp) && ["Season", p.exp ? ord(p.exp + 1) : "Rookie"], CFB ? p.jersey && ["Number", esc(p.jersey)] : p.college && ["College", esc(p.college)]];
  const state = String(p.status || "").toLowerCase().replaceAll("-", " "), hurting = state && !/^(active|news)$/.test(state) ? `<div class="line"><b>${/squad|suspend|exempt/.test(state) ? "" : `${hurt(/day|question|doubt/.test(state), state)} `}${esc(state[0].toUpperCase() + state.slice(1))}</b></div>` : "";

  const html = () => {
    const post = S.phase === "post", strips = ranked ? ranks() : "", every = post ? tables(p.post, p.post_total, true, roles) : tables(p.career, p.total, false, roles);
    const job = [JOB[p.pos] || esc(p.pos || ""), CFB ? CLASS[p.exp] : p.jersey ? `#${esc(p.jersey)}` : ""].filter(Boolean);
    return `<div class="open"><div><div>${lead(t, { name: p.name, sub: [t ? `<a href="${href("team", slugify(team))}">${esc(team)}</a>` : esc(team), ...job].join(", "), num: big, cap, photo: p.headshot || "" })}
      ${hurting}${facts([...four, ...bio, ...pay])}</div></div>
      <div>${strips ? `<section class="sec"><div class="hd"><h2>Ranks</h2><span>Among ${pool.length} ${who}</span></div><div class="strips turf one two-up" style="${css(teamVars(t, TRAIL))}">${strips}</div></section>` : ""}</div></div>
      ${every ? `<section class="sec"><div class="hd"><h2>Career</h2>${p.post ? words("phase", [["", "Regular season"], ["post", "Playoffs"]], S.phase) : ""}</div>${every}</section>` : ""}`;
  };
  return { title: `${p.name}, ${team}`, html, after: slides, set: { phase(v) { S.phase = v; keep({ phase: v }); return ""; } } };
}

export { viewPlayer, playerHref };
