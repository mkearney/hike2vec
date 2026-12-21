// Players: the sortable, filterable table of every player, and each player's own page.

import { $, esc, isNum, fmt, sgn, ord, slugify, art, pctRank, heat, stamp, go } from "./util.js";
import { app, CFB, href } from "./league.js";
import { logo } from "./colors.js";
import { sortTable } from "./tables.js";
import { seg, onSeg } from "./controls.js";
import { get, TEAMS, RATINGS, teams, teamLink, confSelect, inConf } from "./data.js";
import { money, deal, ranks, dealCell } from "./contracts.js";

// ================================================================ PLAYERS
const playerHref = (p, teamSlug) => href("player", teamSlug || slugify(p.team), p.id);
// cls "stretch": the link covers its whole .linkrow, so a tap anywhere on a leaderboard row opens the player
const playerLink = (p, teamSlug, cls = "") => `<a class="plink ${cls}" href="${playerHref(p, teamSlug)}"><b>${esc(p.name)}</b></a>`;
// the table's lead cell: the team's logo, then the name, one link to the player
const playerCell = (p) => `<a class="teamcell" href="${playerHref(p)}">${logo(TEAMS[p.team]).replace("<img ", `<img title="${esc((TEAMS[p.team] || {}).name || p.team)}" `)}<span class="nm">${esc(p.name)}</span></a>`;
// Column definitions (header popovers), in plain language. Value and Impact are worked through in the page intro.
const VAL = (per, n) => `Expected points added (EPA) per ${per}, compared with the league average, so 0 is average. Until the player has enough ${n}, it's pulled toward what a typical backup does.`;
const RAW = (per) => `Expected points added per ${per}, as is: the league average isn't subtracted, and small samples aren't pulled toward a backup.`;
const IMP = (n) => `Points per game the player adds over a typical backup: how far the player's Value is above a backup's, times ${n} per game.`;
// qbWPA (NFL quarterbacks): the change in the team's chance to win on each play the quarterback controls, added up
const WPA = "Quarterback win probability added: how much the plays the quarterback controls moved the team's chance to win, added up. +1.00 is one win. Sacks count three quarters, since the line shares the blame.";
const WPA_PP = "qbWPA per 100 plays the quarterback controls. The league average is above zero, since the average pass gains a little.";
const WPA_ST = "qbWPA per 100 plays, steadied: 1,000 plays at the league average are added before dividing, so a backup's few big plays don't top the list. One season's raw rate swings a lot.";
// receiver WPA (NFL): the same change in the chance to win, on each pass thrown to the player
const RWPA = "Win probability added on passes thrown to the player: how much those plays moved the team's chance to win, added up. +1.00 is one win. The passer has the same plays in qbWPA.";
const RWPA_PP = "Receiving WPA per 100 targets. The league average is above zero, since the average pass gains a little.";
const RWPA_ST = "Receiving WPA per 100 targets, steadied: 200 targets at the league average are added before dividing, so a few big catches don't top the list. One season's raw rate swings a lot.";
const PV = {
  qb: { label: "QB", min: (p) => (p.db_n || 0) >= 40, vol: ["40+ dropbacks", "Any dropbacks"], sort: "db_imp", cols: [
    ["db_n", "Dropbacks", 0, false, "Pass plays: throws, sacks, and scrambles."], ["db_val", "Value", 3, true, VAL("dropback", "dropbacks")], ["db_pp", "EPA/db", 2, true, RAW("dropback")],
    ["db_imp", "Impact", 2, true, IMP("dropbacks")], ["db_epa", "EPA", 1, true, "Total expected points added on the player's dropbacks."],
    ...(CFB ? [] : [["wpa", "qbWPA", 2, true, WPA], ["wpa_st", "Steadied/100", 2, true, WPA_ST]]),
    ["pass_cmp", "Cmp", 0, false, "Completions."], ["pass_att", "Att", 0, false, "Pass attempts."], ["pass_yds", "Yds", 0, false, "Passing yards."],
    ["pass_td", "TD", 0, false, "Touchdown passes."], ["pass_int", "Int", 0, false, "Interceptions thrown."], ["sacked", "Sk", 0, false, "Times sacked."],
    ["rush_yds", "Rush yds", 0, false, "Rushing yards."]] },
  rb: { label: "RB", min: (p) => (p.rush_n || 0) >= 25, vol: ["25+ runs", "Any runs"], sort: "rush_imp", pos: ["RB", "FB"],
    grp: [["RB", "RB", ["RB"]], ["FB", "FB", ["FB"]]], cols: [
    ["rush_n", "Runs", 0, false, "Designed runs the player carried. Quarterback scrambles count as dropbacks instead."], ["rush_val", "Value", 3, true, VAL("run", "runs")], ["rush_pp", "EPA/run", 2, true, RAW("run")],
    ["rush_imp", "Impact", 2, true, IMP("runs")], ["rush_yds", "Yds", 0, false, "Rushing yards."], ["rush_td", "TD", 0, false, "Rushing touchdowns."],
    ["tgt_n", "Targets", 0, false, "Passes thrown to the player."], ["tgt_val", "Rec value", 3, true, "Expected points added per target, compared with the league average."],
    ["rec_yds", "Rec yds", 0, false, "Receiving yards."], ["fum_lost", "Fum", 0, false, "Fumbles lost."]] },
  rec: { label: "WR/TE", min: (p) => (p.tgt_n || 0) >= 15, vol: ["15+ targets", "Any targets"], sort: "tgt_imp", pos: ["WR", "TE"],
    grp: [["WR", "WR", ["WR"]], ["TE", "TE", ["TE"]]], cols: [
    ["tgt_n", "Targets", 0, false, "Passes thrown to the player."], ["tgt_val", "Value", 3, true, VAL("target", "targets")], ["tgt_pp", "EPA/tgt", 2, true, RAW("target")], ["tgt_imp", "Impact", 2, true, IMP("targets")],
    ...(CFB ? [] : [["rwpa", "WPA", 2, true, RWPA], ["rwpa_st", "Steadied/100", 2, true, RWPA_ST]]),
    ["rec", "Rec", 0, false, "Catches."], ["rec_yds", "Yds", 0, false, "Receiving yards."], ["rec_td", "TD", 0, false, "Receiving touchdowns."],
    ["tgt_epa", "EPA", 1, true, "Total expected points added on passes thrown to the player."]] },
  def: { label: "DEF", min: (p) => (p.def_g || 0) >= 3, vol: ["3+ games on D", "Any games on D"], sort: "def_imp", def: true,
    grp: [["DL", "DL", ["DE", "DT", "NT", "DL", "EDGE"]], ["LB", "LB", ["LB", "OLB", "ILB", "MLB"]], ["DB", "DB", ["CB", "S", "SS", "FS", "DB", "SAF", "NB"]]], cols: [
    ["def_val", "Value", 2, true, "Points per game from the plays the player is credited with: sacks, interceptions, forced fumbles, pass breakups, QB hits, and a quarter credit for tackles that stop a play. Until the player has enough games, it's pulled toward a below-average regular."],
    ["def_imp", "Impact", 2, true, "The player's Value minus what a below-average regular at the same position makes (defensive line, linebacker, or defensive back), in points per game."],
    ["def_epa", "EPA", 1, true, "Total points credited for the plays the player made."], ["tackles", "Tkl", 0, false, "Tackles."], ["sacks", "Sacks", 1, false, "Sacks."],
    ["tfl", "TFL", 0, false, "Tackles for loss: stops behind the line of scrimmage."], ["qb_hits", "QB hits", 0, false, "Hits on the quarterback while throwing."],
    ["ints", "Int", 0, false, "Interceptions."], ["pd", "PD", 0, false, "Passes defended: breakups and interceptions."], ["def_td", "TD", 0, false, "Defensive touchdowns."]] },
  k: { label: "K", min: (p) => (p.fga || 0) + (p.xpa || 0) > 0, sort: "fgm", cols: [["fgm", "FGM", 0, false, "Field goals made."], ["fga", "FGA", 0, false, "Field goals attempted."],
    ["xpm", "XPM", 0, false, "Extra points made."], ["xpa", "XPA", 0, false, "Extra points attempted."]] },
};
// Contracts (NFL): the tab's Impact, then pay, years left, and the deal rating
const KCOLS = [["apy", "Per year", "Average salary per year over the whole contract."],
  ["yrs", "Yrs", "Seasons left on the contract, counting this one."],
  ["k_score", "Deal", "Impact this season ranked against pay, among players at the same position. Paid like the 5th best and playing like the 5th best is Fair."]];
// definitions by field, for the player page's season tables
const PDEF = Object.assign(Object.fromEntries(Object.values(PV).flatMap((v) => v.cols.map((c) => [c[0], c[4]]))), {
  wpa: WPA, wpa_pp: WPA_PP, rwpa: RWPA, rwpa_pp: RWPA_PP, def_g: "Games whose play-by-play names the tacklers.",
  rush_att: "Rushing attempts.", targets: "Passes thrown to the player.",
  rush_rel: "Expected points added per run, compared with that season's league average. It isn't pulled toward a backup.",
  tgt_rel: "Expected points added per target, compared with that season's league average. It isn't pulled toward a backup." });
// Filters. By default each tab shows players with enough plays for a steady number (40+ dropbacks, say). A team link
// shows the whole roster instead. The position menu is per tab, so it resets when the tab changes.
const PF_DEF = { team: "", conf: "", q: "", everyone: false, gmin: 0, grp: "" };
const PF = { view: "qb", mode: "stats", sort: "db_imp", dir: -1, limit: 100, ...PF_DEF };
const HAS_K = !CFB;   // contracts: NFL only
const modeSort = (v) => (PF.mode === "contracts" ? (v === "k" ? "apy" : "k_score") : PV[v].sort);
async function viewPlayers(_, params) {
  const [d] = await Promise.all([get("players.json"), teams()]);
  // raw EPA per play in each role, next to Value (which is vs average and shrunk)
  for (const p of d.players) for (const r of ["db", "rush", "tgt"]) if (p[`${r}_n`] > 0 && isNum(p[`${r}_epa`])) p[`${r}_pp`] = p[`${r}_epa`] / p[`${r}_n`];
  if (params.has("team")) { PF.team = params.get("team"); if (PF.team) { PF.everyone = true; PF.gmin = 0; PF.conf = ""; } }  // "?team=" clears it
  const gmax = Math.max(0, ...d.players.map((p) => p.g || 0));
  // A team link (/nfl/players/?team=X) opens that team's list under its own heading.
  const tv = params.get("team");
  app.innerHTML = `
      <div class="page-head"><div>${tv ? `<h1>${esc(tv)} players</h1>
        <p class="sub">${d.season} season. <a href="${href("team", slugify(tv))}">Team page</a> · <a href="${href("players")}">All players</a></p></div></div>` : `<div class="title-row"><h1>Players</h1>${stamp([`${d.season} season`])}</div></div>${art("neural")}</div>`}
      <div class="controls">${seg("pview", Object.entries(PV).map(([k, v]) => [k, v.label]), PF.view)}${HAS_K ? seg("pmode", [["stats", "Stats"], ["contracts", "Contracts"]], PF.mode) : ""}</div>
      <div class="controls filters">
        <input type="search" id="pq" placeholder="Search players…" value="${esc(PF.q)}" aria-label="Search players">
        <div class="fsel">${confSelect("pconf", PF.conf, RATINGS.teams, CFB ? "All conferences" : "All divisions")}
        <select id="pteam" aria-label="Team"></select>
        <select id="pgrp" aria-label="Position"></select>
        <select id="pvol" aria-label="Minimum plays"></select>
        <select id="pgmin" aria-label="Minimum games played">${[0, 2, 4, 6, 8, 10, 12, 14, 16].filter((g) => g <= Math.max(gmax, PF.gmin)).map((g) => `<option value="${g}" ${g === PF.gmin ? "selected" : ""}>${g ? `${g}+ games` : "Any games"}</option>`).join("")}</select></div>
        <span class="fsum"><button type="button" class="chip" id="preset" hidden>Reset filters</button><span id="pcount" class="small muted"></span></span>
      </div>
      <div class="card flush tbl-wrap"><table id="ptbl" class="players-table stick2"></table></div>
      <div id="pmore" style="margin-top:10px"></div>`;
  // The position and minimum-plays menus follow the tab; a tab without either hides it.
  const tabMenus = () => {
    const V = PV[PF.view];
    $("#pgrp").hidden = !V.grp;
    $("#pgrp").innerHTML = V.grp ? `<option value="">All positions</option>${V.grp.map(([k, l]) => `<option value="${k}" ${k === PF.grp ? "selected" : ""}>${l}</option>`).join("")}` : "";
    $("#pvol").hidden = !V.vol;
    $("#pvol").innerHTML = V.vol ? `<option value="0" ${PF.everyone ? "" : "selected"}>${V.vol[0]}</option><option value="1" ${PF.everyone ? "selected" : ""}>${V.vol[1]}</option>` : "";
  };
  // The team menu lists only the chosen conference's teams.
  const teamOpts = () => {
    const ts = RATINGS.teams.filter((t) => inConf(t, PF.conf)).map((t) => t.team).sort();
    if (PF.team && !ts.includes(PF.team)) PF.team = "";
    $("#pteam").innerHTML = `<option value="">All teams</option>${ts.map((t) => `<option ${t === PF.team ? "selected" : ""}>${esc(t)}</option>`).join("")}`;
  };
  tabMenus(); teamOpts();
  const redraw = () => { PF.limit = 100; drawPlayers(d); };
  onSeg("pview", (v) => { PF.view = v; PF.sort = modeSort(v); PF.dir = -1; PF.grp = ""; tabMenus(); redraw(); });
  if (HAS_K) onSeg("pmode", (m) => { PF.mode = m; PF.sort = modeSort(PF.view); PF.dir = -1; redraw(); });
  $("#pgrp").addEventListener("change", (e) => { PF.grp = e.target.value; redraw(); });
  $("#pconf").addEventListener("change", (e) => { PF.conf = e.target.value; teamOpts(); redraw(); });
  // Picking a team shows its whole roster: the plays and games cutoffs drop to none.
  $("#pteam").addEventListener("change", (e) => {
    PF.team = e.target.value;
    if (PF.team) { PF.everyone = true; PF.gmin = 0; $("#pvol").value = "1"; $("#pgmin").value = "0"; }
    redraw();
  });
  $("#pvol").addEventListener("change", (e) => { PF.everyone = e.target.value === "1"; redraw(); });
  $("#pgmin").addEventListener("change", (e) => { PF.gmin = Number(e.target.value); redraw(); });
  $("#pq").addEventListener("input", (e) => { PF.q = e.target.value; redraw(); });
  $("#preset").addEventListener("click", () => {
    Object.assign(PF, PF_DEF);
    // a team's own list goes back to the league-wide page
    if (new URLSearchParams(location.search).get("team")) { go(href("players")); return; }
    $("#pq").value = ""; $("#pconf").value = ""; $("#pgmin").value = "0";
    tabMenus(); teamOpts(); redraw();
  });
  drawPlayers(d);
}
function drawPlayers(d) {
  const V = PV[PF.view], q = PF.q.toLowerCase();
  const isDef = (p) => !["QB", "RB", "FB", "WR", "TE", "K", "PK", "P", "OT", "G", "C", "OL", "T"].includes(p.pos);
  const grp = V.grp && PF.grp ? (V.grp.find((g) => g[0] === PF.grp) || [])[2] : null;
  let rows = d.players.filter((p) => (!PF.team || p.team === PF.team) && (!PF.conf || inConf(TEAMS[p.team] || {}, PF.conf))
    && (!q || p.name.toLowerCase().includes(q)) && (PF.everyone || !V.vol || V.min(p)) && (p.g || 0) >= PF.gmin
    && (!V.pos || V.pos.includes(p.pos)) && (!V.def || isDef(p)) && (PF.view !== "k" || ["K", "PK"].includes(p.pos))
    && (!grp || grp.includes(p.pos)));
  if (PF.view === "k") rows = rows.filter(V.min);  // kickers with an attempt
  const K = HAS_K && PF.mode === "contracts";
  if (K) rows = rows.filter((p) => isNum(p.apy));
  // A menu set away from its default is tinted, and Reset shows, so a filter that hides players is never invisible.
  const off = Object.keys(PF_DEF).filter((k) => PF[k] !== PF_DEF[k]);
  [["#pconf", "conf"], ["#pteam", "team"], ["#pgrp", "grp"], ["#pvol", "everyone"], ["#pgmin", "gmin"]].forEach(([id, k]) => $(id).classList.toggle("set", off.includes(k)));
  $("#preset").hidden = !off.length;
  // rank, then the player with the team's logo, like a team in Ratings; then position (on a tab with more than one)
  // and Impact first, so a phone shows all four without scrolling
  const cols = [{ k: "_n", label: "#", cls: "rownum", nosort: true, fmt: (p, i) => i + 1 },
    { k: "name", label: "Player", cls: "l", asc: true, fmt: playerCell }];
  if (V.grp) cols.push({ k: "pos", label: "Pos", cls: K ? "l faint k-hide" : "l faint", asc: true });
  // Impact (then WPA, on the QB and WR/TE tabs), Value, EPA per play, and plays lead; the counting stats follow in their own order
  const lead = ["_imp", "wpa", "wpa_st", "_val", "_pp", "_n"], rank = ([k]) => { const i = lead.findIndex((x) => k.endsWith(x)); return i < 0 ? 9 : i; };
  const stat = K ? V.cols.filter(([k]) => k === V.sort && k.endsWith("_imp")) : V.cols.slice().sort((x, y) => rank(x) - rank(y));
  stat.forEach(([k, label, dg, signed, title]) => {
    const dist = rows.map((r) => r[k]).filter(isNum);
    cols.push({ k, label, title, fmt: (p) => !isNum(p[k]) ? `<span class="faint">–</span>` : signed ? `<span class="heat" style="${heat(pctRank(dist, p[k]))}">${sgn(p[k], dg)}</span>` : fmt(p[k], dg) });
  });
  if (K) KCOLS.filter(([k]) => PF.view !== "k" || k !== "k_score").forEach(([k, label, title]) => cols.push({ k, label, title,
    fmt: (p) => k === "k_score" ? dealCell(p) : k === "yrs" ? fmt(p.yrs, 0) : `<span class="num">${money(p[k])}</span>` }));
  if (!K) cols.push({ k: "g", label: "G", title: "Games played." });
  const n = rows.length;
  $("#ptbl").classList.toggle("kmode", K);
  sortTable($("#ptbl"), rows, cols, { ...PF, set sort(v) { PF.sort = v; }, get sort() { return PF.sort; }, set dir(v) { PF.dir = v; }, get dir() { return PF.dir; } }, () => drawPlayers(d));
  if (!n) $("#ptbl tbody").innerHTML = `<tr><td colspan="${cols.length}" class="l faint">No players match.</td></tr>`;
  $("#pcount").textContent = `${n.toLocaleString()} ${n === 1 ? "player" : "players"}`;
  const shown = Math.min(n, PF.limit);
  $("#pmore").innerHTML = n > shown ? `<button class="chip" id="pm1">Show 200 more</button> <button class="chip" id="pm2">Show all ${n.toLocaleString()}</button>` : "";
  if (n > shown) {
    $("#pm1").addEventListener("click", () => { PF.limit += 200; drawPlayers(d); });
    $("#pm2").addEventListener("click", () => { PF.limit = n; drawPlayers(d); });
  }
}

// The player's own page leads with the site's estimates: this season's Impact and qbWPA, then Value, Impact, and
// qbWPA by season with a career line. Box scores, which are easy to find elsewhere, fold away below.
const ROLE = { db: ["Passing", "qb", "QBs", "dropbacks"], rush: ["Rushing", "rb", "backs", "runs"], tgt: ["Receiving", "rec", "receivers", "targets"] };
async function viewPlayer(teamSlug, _, pid) {
  const [d, all] = await Promise.all([get(`players/${teamSlug}.json`), get("players.json")]);
  const p = d.players[pid];
  if (!p) { app.innerHTML = `<div class="card">Player not found on this roster. <a href="${href("players")}">All players</a></div>`; return; }
  const cur = all.players.find((x) => x.id === pid);
  const team = TEAMS[d.team];
  const bio = [p.pos, p.jersey ? `#${p.jersey}` : null, p.height, p.weight, isNum(p.age) ? `age ${p.age}` : null, isNum(p.exp) ? `${p.exp ? p.exp + " yrs" : "rookie"}` : null, p.college].filter(Boolean).map(esc).join(" · ");
  const C = p.career, T = p.total || null;
  // qbWPA per 100 plays and receiving WPA per 100 targets, for each season and the career line
  for (const r of [...C, ...(T ? [T] : [])]) {
    if (r.wpa_n > 0 && isNum(r.wpa)) r.wpa_pp = (100 * r.wpa) / r.wpa_n;
    if (r.rwpa_n > 0 && isNum(r.rwpa)) r.rwpa_pp = (100 * r.rwpa) / r.rwpa_n;
  }
  const has = (k) => C.some((r) => isNum(r[k]));
  const cell = (v, dg) => (typeof dg === "string" ? sgn(v, Number(dg.slice(1))) : fmt(v, dg));
  // one season table: a row per season and team with any of the keys, then the career line when given
  const block = (title, keys, total) => {
    const ks = keys.filter(([k]) => has(k));
    if (!ks.length) return "";
    const rows = C.filter((r) => ks.some(([k]) => isNum(r[k])));
    const foot = total ? `<tr class="total"><td class="l">Career</td><td class="l"></td><td>${total.g}</td>${ks.map(([k, , dg]) => `<td class="num">${isNum(total[k]) ? cell(total[k], dg) : ""}</td>`).join("")}</tr>` : "";
    return `<div class="section card flush"><div style="padding:16px 20px 6px"><h2>${title}</h2></div><div class="tbl-wrap"><table class="career"><thead><tr><th class="l nosort">Season</th><th class="l nosort">Team</th><th class="nosort">G</th>${ks.map(([k, l, , t]) => `<th class="nosort" title="${esc(t || PDEF[k] || "")}">${l}</th>`).join("")}</tr></thead>
        <tbody>${rows.map((r) => `<tr><td class="l">${r.season}</td><td class="l">${TEAMS[r.team] ? teamLink(r.team) : esc(r.team || "")}</td><td>${r.g}</td>${ks.map(([k, , dg]) => `<td class="num">${cell(r[k], dg)}</td>`).join("")}</tr>`).join("")}${foot}</tbody></table></div></div>`;
  };
  // Value tables: defense first for a defender, otherwise the roles by career plays
  const tot = (k) => (T && T[k]) || C.reduce((a, r) => a + (r[k] || 0), 0);
  const value = {
    db: [["db_n", "Dropbacks", 0], ["db_val", "Value", "s3"], ["db_imp", "Impact", "s2"], ["wpa", "qbWPA", "s2"], ["wpa_pp", "Per 100", "s2"]],
    rush: [["rush_n", "Runs", 0], ["rush_val", "Value", "s3"], ["rush_imp", "Impact", "s2"]],
    tgt: [["tgt_n", "Targets", 0], ["tgt_val", "Value", "s3"], ["tgt_imp", "Impact", "s2"], ["rwpa", "WPA", "s2"], ["rwpa_pp", "Per 100", "s2"]] };
  // a role with a handful of career plays (a running back's trick-play pass) gets no table, unless it's the only one
  let roles = Object.keys(ROLE).filter((k) => has(k + "_n")).sort((a, b) => tot(b + "_n") - tot(a + "_n"));
  roles = roles.filter((k, i) => i === 0 || tot(k + "_n") >= 20);
  // the games a defender is graded on, when the play-by-play skipped some of the games played
  const dg = C.some((r) => isNum(r.def_g) && r.def_g !== r.g) ? [["def_g", "Graded", 0]] : [];
  const dval = block("Defensive value", [...dg, ["def_val", "Value", 2], ["def_imp", "Impact", "s2"], ["def_epa", "EPA", 1, "Total points credited for the plays the player made."]], T);
  const vals = `${dval}${roles.map((k) => block(`${ROLE[k][0]} value`, value[k], T)).join("")}`;
  // this season's tiles, each ranked among the players its Players tab shows by default
  const rankIn = (k, inPop) => {
    if (!cur || !isNum(cur[k]) || !inPop(cur)) return null;
    const pop = all.players.filter((x) => inPop(x) && isNum(x[k]));
    return `${ord(1 + pop.filter((x) => x[k] > cur[k]).length)} of ${pop.length}`;
  };
  const onTab = (v) => (x) => PV[v].min(x) && (!PV[v].pos || PV[v].pos.includes(x.pos));
  const tile = (title, k, v, r) => `<div class="tile" title="${esc(title)}"><span class="k">${k}</span><span class="v num">${v}</span><span class="r">${r}</span></div>`;
  const tl = [];
  if (cur) for (const k of roles.filter((k) => cur[k + "_n"])) {
    const [name, tab, noun, plays] = ROLE[k], rk = rankIn(k + "_imp", onTab(tab));
    tl.push(tile(`${all.season} Impact: ${IMP(plays)} Value, EPA per play above average and shrunk toward a backup, is ${sgn(cur[k + "_val"], 3)} on ${cur[k + "_n"]} ${plays}.`,
      `${name} impact`, sgn(cur[k + "_imp"], 2), `pts/g · ${rk ? `${rk} ${noun}` : `${cur[k + "_n"]} ${plays}`}`));
    if (k === "db" && cur.wpa_n > 0) {
      const rw = rankIn("wpa", onTab("qb"));
      tl.push(tile(`${all.season} ${WPA}`, "qbWPA", sgn(cur.wpa, 2), `wins · ${rw ? `${rw} QBs` : `${cur.wpa_n} plays`}`));
      tl.push(tile(`${all.season}: ${WPA_PP} One season's rate swings a lot, so the steadied rate adds 1,000 plays at the league average.`,
        "qbWPA per 100 plays", sgn((100 * cur.wpa) / cur.wpa_n, 2), `steadied ${sgn(cur.wpa_st, 2)}${isNum(all.wpa_lg) ? ` · avg ${sgn(all.wpa_lg, 2)}` : ""}`));
    }
    if (k === "tgt" && cur.rwpa_n > 0) {
      const rw = rankIn("rwpa", onTab("rec"));
      tl.push(tile(`${all.season} ${RWPA}`, "Receiving WPA", sgn(cur.rwpa, 2), `wins · ${rw ? `${rw} receivers` : `${cur.rwpa_n} targets`}`));
    }
  }
  if (cur && isNum(cur.def_imp)) {
    const g = PV.def.grp.find(([, , ps]) => ps.includes(cur.pos)), rk = rankIn("def_imp", (x) => PV.def.min(x) && (!g || g[2].includes(x.pos)));
    tl.push(tile(`${all.season} Impact: ${PDEF.def_imp} Value, points per game from the plays the player made, is ${fmt(cur.def_val, 2)}. It can't see coverage or blocking.`,
      "Defensive impact", sgn(cur.def_imp, 2), `pts/g · ${rk ? `${rk}${g ? ` ${g[1]}s` : ""}` : `${cur.def_g} games`}`));
  }
  // contract (NFL): pay per year and seasons left, then the deal rating with the ranks behind it
  const kd = cur && isNum(cur.k_score) ? deal(cur.k_score) : null;
  if (cur && isNum(cur.apy)) {
    tl.push(`<div class="tile" title="${esc(KCOLS[0][2])}"><span class="k">Contract</span><span class="v num">${money(cur.apy)}</span><span class="r">per year · ${cur.yrs} ${cur.yrs === 1 ? "season" : "seasons"} left</span></div>`);
    if (kd) tl.push(`<div class="tile" title="${esc(KCOLS[2][2])}"><span class="k">Deal</span><span class="v kd${kd[2]}">${kd[1]}</span><span class="r">${esc(ranks(cur))}</span></div>`);
  }
  // what the numbers mean, for the tables shown
  const off = roles.length > 0, wpa = roles.includes("db") && has("wpa"), rwpa = roles.includes("tgt") && has("rwpa"), def = !!dval;
  const note = [off ? "Value is expected points added (EPA) per play, compared with that season's league average. Until a player has enough plays, it's pulled toward what a typical backup does. Impact is points per game over that backup." : "",
    wpa ? "qbWPA adds up how much the quarterback's plays moved the team's chance to win, so +1.00 is one win. One season's rate swings a lot: it takes about 1,000 plays, close to two seasons, before it's half skill and half luck. The steadied rate adds 1,000 plays at the league average to allow for that." : "",
    rwpa ? "Receiving WPA adds up how much the passes thrown to the player moved the team's chance to win. The passer gets the same plays in qbWPA. A receiver's rate takes about 200 targets before it's half skill and half luck." : "",
    def ? "A defender's Value is points per game from the plays the player is credited with, pulled toward a below-average regular. Impact is Value minus what a below-average regular at the same position makes." : ""].filter(Boolean).join(" ");
  const box = [block("Passing", [["pass_cmp", "Cmp", 0], ["pass_att", "Att", 0], ["pass_yds", "Yds", 0], ["pass_td", "TD", 0], ["pass_int", "Int", 0], ["sacked", "Sk", 0]]),
    block("Rushing", [["rush_att", "Att", 0], ["rush_yds", "Yds", 0], ["rush_td", "TD", 0]]),
    block("Receiving", [["targets", "Tgt", 0], ["rec", "Rec", 0], ["rec_yds", "Yds", 0], ["rec_td", "TD", 0]]),
    block("Defense", [["tackles", "Tkl", 0], ["sacks", "Sacks", 1], ["tfl", "TFL", 0], ["ints", "Int", 0], ["pd", "PD", 0]]),
    block("Kicking", [["fgm", "FGM", 0], ["fga", "FGA", 0]])].join("");
  app.innerHTML = `
      <div class="card"><div class="team-hero">${p.headshot ? `<img class="logo lg" style="border-radius:50%;object-fit:cover;background:var(--surface-2)" src="${esc(p.headshot)}" alt="" onerror="this.style.visibility='hidden'">` : logo(team, "lg")}
        <div class="meta"><h1>${esc(p.name)}</h1><div class="badges">${teamLink(d.team, team)}<span class="muted small">${bio}</span>${p.status && p.status !== "Active" ? `<span class="pill bad">${esc(p.status)}</span>` : ""}</div></div></div></div>
      ${tl.length ? `<div class="section tiles">${tl.join("")}</div>` : ""}
      ${vals}${note ? `<p class="note">${note}</p>` : ""}
      ${box ? `<details class="section fold"><summary>Box scores by season</summary>${box}</details>` : ""}`;
}

export { playerHref, playerLink, playerCell, viewPlayers, viewPlayer };
