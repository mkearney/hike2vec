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
const AVG = `compared with what an average ${CFB ? "team at the same level (FBS or FCS)" : "offense"} gets from the same defenses`;
const VAL = (per, n) => `Expected points added (EPA) per ${per}, ${AVG}. So 0 is average. Until the player has enough ${n}, it's pulled toward a little below average.`;
const RAW = (per) => `Expected points added per ${per}, as is: the opponents aren't taken out, and small samples aren't pulled toward average.`;
const IMP = (n) => `Points per game the player adds over a typical backup: how far the player's Value is above a backup's, times ${n} per game.`;
// WPA (NFL, every player): wins above an average player at the position, from every play the player was on the field for
const WPA = "Win probability added: how many wins the player's plays and snaps were worth this season, compared with an average player at the position. +1.00 is one win. A small sample is pulled toward average.";
const WCOL = CFB ? [] : [["wpa", "WPA", 2, true, WPA]];
const SNAPS = "Snaps played on offense, defense, and special teams.";
// NFL: the regular season, or the playoffs once somebody has been in them ("post", the same stats). There, Value
// starts from the player's own regular season instead of a backup's.
const PHASES = [["reg", "Regular season"], ["post", "Postseason"]];
const postDef = (t) => t.replace(/Until the player has enough [^.]*\./, "It starts from the player's regular-season Value, so a few games only move it so far.").replace("this season", "this postseason");
// cut: a tab shows players with enough of one thing for a steady number: [field, regular season, postseason, its name]
const PV = {
  qb: { label: "QB", cut: ["db_n", 40, 10, "dropbacks"], sort: "db_imp", cols: [
    ["db_n", "Dropbacks", 0, false, "Pass plays: throws, sacks, and scrambles."], ["db_val", "Value", 3, true, VAL("dropback", "dropbacks")], ["db_pp", "EPA/db", 2, true, RAW("dropback")],
    ["db_imp", "Impact", 2, true, IMP("dropbacks")], ["db_epa", "EPA", 1, true, "Total expected points added on the player's dropbacks."],
    ...WCOL,
    ["pass_cmp", "Cmp", 0, false, "Completions."], ["pass_att", "Att", 0, false, "Pass attempts."], ["pass_yds", "Yds", 0, false, "Passing yards."],
    ["pass_td", "TD", 0, false, "Touchdown passes."], ["pass_int", "Int", 0, false, "Interceptions thrown."], ["sacked", "Sk", 0, false, "Times sacked."],
    ["rush_yds", "Rush yds", 0, false, "Rushing yards."]] },
  rb: { label: "RB", cut: ["rush_n", 25, 5, "runs"], sort: "rush_imp", pos: ["RB", "FB"],
    grp: [["RB", "RB", ["RB"]], ["FB", "FB", ["FB"]]], cols: [
    ["rush_n", "Runs", 0, false, "Designed runs the player carried. Quarterback scrambles count as dropbacks instead."], ["rush_val", "Value", 3, true, VAL("run", "runs")], ["rush_pp", "EPA/run", 2, true, RAW("run")],
    ["rush_imp", "Impact", 2, true, IMP("runs")], ...WCOL, ["rush_yds", "Yds", 0, false, "Rushing yards."], ["rush_td", "TD", 0, false, "Rushing touchdowns."],
    ["tgt_n", "Targets", 0, false, "Passes thrown to the player."], ["tgt_val", "Rec value", 3, true, `Expected points added per target, ${AVG}.`],
    ["rec_yds", "Rec yds", 0, false, "Receiving yards."], ["fum_lost", "Fum", 0, false, "Fumbles lost."]] },
  rec: { label: "WR/TE", cut: ["tgt_n", 15, 3, "targets"], sort: "tgt_imp", pos: ["WR", "TE"],
    grp: [["WR", "WR", ["WR"]], ["TE", "TE", ["TE"]]], cols: [
    ["tgt_n", "Targets", 0, false, "Passes thrown to the player."], ["tgt_val", "Value", 3, true, VAL("target", "targets")], ["tgt_pp", "EPA/tgt", 2, true, RAW("target")], ["tgt_imp", "Impact", 2, true, IMP("targets")],
    ...WCOL,
    ["rec", "Rec", 0, false, "Catches."], ["rec_yds", "Yds", 0, false, "Receiving yards."], ["rec_td", "TD", 0, false, "Receiving touchdowns."],
    ["tgt_epa", "EPA", 1, true, "Total expected points added on passes thrown to the player."]] },
  // linemen: their only number is WPA, so there's no tab in college
  ...(CFB ? {} : { ol: { label: "OL", cut: ["snaps", 200, 20, "snaps"], sort: "wpa", pos: ["OT", "T", "G", "OG", "C", "OL"],
    grp: [["OT", "OT", ["OT", "T"]], ["G", "G", ["G", "OG"]], ["C", "C", ["C"]]], cols: [...WCOL, ["snaps", "Snaps", 0, false, SNAPS]] } }),
  def: { label: "DEF", cut: ["def_g", 3, 1, "games on D"], sort: "def_imp", def: true,
    grp: [["DL", "DL", ["DE", "DT", "NT", "DL", "EDGE"]], ["LB", "LB", ["LB", "OLB", "ILB", "MLB"]], ["DB", "DB", ["CB", "S", "SS", "FS", "DB", "SAF", "NB"]]], cols: [
    ["def_val", "Value", 2, true, "Points per game from the plays the player is credited with: sacks, interceptions, forced fumbles, pass breakups, QB hits, and a quarter credit for tackles that stop a play. Until the player has enough games, it's pulled toward a below-average regular."],
    ["def_imp", "Impact", 2, true, "The player's Value minus what a below-average regular at the same position makes (defensive line, linebacker, or defensive back), in points per game."],
    ...WCOL,
    ["def_epa", "EPA", 1, true, "Total points credited for the plays the player made."], ["tackles", "Tkl", 0, false, "Tackles."], ["sacks", "Sacks", 1, false, "Sacks."],
    ["tfl", "TFL", 0, false, "Tackles for loss: stops behind the line of scrimmage."], ["qb_hits", "QB hits", 0, false, "Hits on the quarterback while throwing."],
    ["ints", "Int", 0, false, "Interceptions."], ["pd", "PD", 0, false, "Passes defended: breakups and interceptions."], ["def_td", "TD", 0, false, "Defensive touchdowns."]] },
  k: { label: CFB ? "K" : "K/P", min: (p) => (p.fga || 0) + (p.xpa || 0) + (CFB ? 0 : p.punts || 0) > 0, sort: CFB ? "fgm" : "wpa", pos: CFB ? ["K", "PK"] : ["K", "PK", "P"],
    grp: CFB ? null : [["K", "K", ["K", "PK"]], ["P", "P", ["P"]]], cols: [...WCOL,
    ["fgm", "FGM", 0, false, "Field goals made."], ["fga", "FGA", 0, false, "Field goals attempted."],
    ["xpm", "XPM", 0, false, "Extra points made."], ["xpa", "XPA", 0, false, "Extra points attempted."],
    ...(CFB ? [] : [["punts", "Punts", 0, false, "Punts."], ["punt_avg", "Yds/punt", 1, false, "Yards per punt."]])] },
};
// Contracts (NFL): the tab's Impact, then pay, years left, and the deal rating
const KCOLS = [["apy", "Per year", "Average salary per year over the whole contract."],
  ["yrs", "Yrs", "Seasons left on the contract, counting this one."],
  ["k_score", "Deal", "Impact this season ranked against pay, among players at the same position. Paid like the 5th best and playing like the 5th best is Fair."]];
// definitions by field, for the player page's season tables
const PDEF = Object.assign(Object.fromEntries(Object.values(PV).flatMap((v) => v.cols.map((c) => [c[0], c[4]]))), {
  wpa: WPA.replace(" this season", ""), snaps: SNAPS, def_g: "Games whose play-by-play names the tacklers.",
  rush_att: "Rushing attempts.", targets: "Passes thrown to the player." });
const enough = (V, p, post) => (V.cut ? (p[V.cut[0]] || 0) >= V.cut[post ? 2 : 1] : V.min(p));
// Filters. By default each tab shows players with enough plays for a steady number (40+ dropbacks, say), and in college
// the FBS, since each level is compared with its own average. A team link shows the whole roster instead. The position
// menu is per tab, so it resets when the tab changes.
const PF_DEF = { team: "", conf: CFB ? "FBS" : "", q: "", everyone: false, gmin: 0, grp: "" };
const PF = { view: "qb", mode: "stats", phase: "reg", sort: "db_imp", dir: -1, limit: 100, ...PF_DEF };
const HAS_K = !CFB;   // contracts: NFL only
const RATED = (v) => v !== "k" && v !== "ol";   // positions with an Impact, so contracts can be rated
const isPost = () => PF.phase === "post" && PF.mode === "stats";      // contracts are rated on the regular season
const inPhase = (ps) => (isPost() ? ps.filter((p) => p.post).map((p) => ({ id: p.id, name: p.name, team: p.team, pos: p.pos, ...p.post })) : ps.filter((p) => p.g > 0 || !p.post));
const modeSort = (v) => (PF.mode === "contracts" ? (RATED(v) ? "k_score" : "apy") : PV[v].sort);
async function viewPlayers(_, params) {
  const [d] = await Promise.all([get("players.json"), teams()]);
  // raw EPA per play in each role, next to Value (which is vs average and shrunk)
  for (const p of d.players.flatMap((x) => (x.post ? [x, x.post] : [x]))) {
    for (const r of ["db", "rush", "tgt"]) if (p[`${r}_n`] > 0 && isNum(p[`${r}_epa`])) p[`${r}_pp`] = p[`${r}_epa`] / p[`${r}_n`];
    if (p.punts > 0 && isNum(p.punt_yds)) p.punt_avg = p.punt_yds / p.punts;
  }
  const hasPost = d.players.some((p) => p.post);
  if (!hasPost) PF.phase = "reg";
  if (params.has("team")) { PF.team = params.get("team"); if (PF.team) { PF.everyone = true; PF.gmin = 0; PF.conf = ""; } }  // "?team=" clears it
  // A team link (/nfl/players/?team=X) opens that team's list under its own heading.
  const tv = params.get("team");
  app.innerHTML = `
      <div class="page-head"><div>${tv ? `<h1>${esc(tv)} players</h1>
        <p class="sub">${d.season} season. <a href="${href("team", slugify(tv))}">Team page</a> · <a href="${href("players")}">All players</a></p></div></div>` : `<div class="title-row"><h1>Players</h1>${stamp([`${d.season} season`])}</div></div>${art("neural")}</div>`}
      <div class="controls">${seg("pview", Object.entries(PV).map(([k, v]) => [k, v.label]), PF.view)}${hasPost ? seg("pphase", PHASES, PF.phase) : ""}${HAS_K ? seg("pmode", [["stats", "Stats"], ["contracts", "Contracts"]], PF.mode) : ""}</div>
      <div class="controls filters">
        <input type="search" id="pq" placeholder="Search players…" value="${esc(PF.q)}" aria-label="Search players">
        <div class="fsel">${confSelect("pconf", PF.conf, RATINGS.teams, CFB ? "All conferences" : "All divisions")}
        <select id="pteam" aria-label="Team"></select>
        <select id="pgrp" aria-label="Position"></select>
        <select id="pvol" aria-label="Minimum plays"></select>
        <select id="pgmin" aria-label="Minimum games played"></select></div>
        <span class="fsum"><button type="button" class="chip" id="preset" hidden>Reset filters</button><span id="pcount" class="small muted"></span></span>
      </div>
      <div class="card flush tbl-wrap"><table id="ptbl" class="players-table stick2"></table></div>
      <div id="pmore" style="margin-top:10px"></div>`;
  // The position and minimum-plays menus follow the tab, and the two minimums follow the part of the season; a tab
  // without one hides it.
  const tabMenus = () => {
    const V = PV[PF.view];
    $("#pgrp").hidden = !V.grp;
    $("#pgrp").innerHTML = V.grp ? `<option value="">All positions</option>${V.grp.map(([k, l]) => `<option value="${k}" ${k === PF.grp ? "selected" : ""}>${l}</option>`).join("")}` : "";
    const cut = V.cut ? V.cut[isPost() ? 2 : 1] : 0;
    $("#pvol").hidden = cut < 2;
    $("#pvol").innerHTML = cut ? `<option value="0" ${PF.everyone ? "" : "selected"}>${cut}+ ${V.cut[3]}</option><option value="1" ${PF.everyone ? "selected" : ""}>Any ${V.cut[3]}</option>` : "";
    const gmax = Math.max(PF.gmin, ...inPhase(d.players).map((p) => p.g || 0));
    $("#pgmin").innerHTML = [0, 2, 4, 6, 8, 10, 12, 14, 16].filter((g) => g <= gmax).map((g) => `<option value="${g}" ${g === PF.gmin ? "selected" : ""}>${g ? `${g}+ games` : "Any games"}</option>`).join("");
    if (hasPost) $("#pphase").hidden = PF.mode === "contracts";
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
  if (HAS_K) onSeg("pmode", (m) => { PF.mode = m; PF.sort = modeSort(PF.view); PF.dir = -1; if (PF.phase === "post") PF.gmin = 0; tabMenus(); redraw(); });
  if (hasPost) onSeg("pphase", (v) => { PF.phase = v; PF.gmin = 0; tabMenus(); redraw(); });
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
    $("#pq").value = ""; $("#pconf").value = PF_DEF.conf; $("#pgmin").value = "0";
    tabMenus(); teamOpts(); redraw();
  });
  drawPlayers(d);
}
function drawPlayers(d) {
  const V = PV[PF.view], q = PF.q.toLowerCase();
  const isDef = (p) => !["QB", "RB", "FB", "WR", "TE", "K", "PK", "P", "LS", "OT", "G", "C", "OL", "T", "OG"].includes(p.pos);
  const grp = V.grp && PF.grp ? (V.grp.find((g) => g[0] === PF.grp) || [])[2] : null;
  let rows = inPhase(d.players).filter((p) => (!PF.team || p.team === PF.team) && (!PF.conf || inConf(TEAMS[p.team] || {}, PF.conf))
    && (!q || p.name.toLowerCase().includes(q)) && (PF.everyone || !V.cut || enough(V, p, isPost())) && (p.g || 0) >= PF.gmin
    && (!V.pos || V.pos.includes(p.pos)) && (!V.def || isDef(p))
    && (!grp || grp.includes(p.pos)));
  if (PF.view === "k") rows = rows.filter(V.min);  // kickers with an attempt, punters with a punt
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
  if (V.grp) cols.push({ k: "pos", label: "Pos", cls: K ? "l faint k-hide" : "l faint", asc: true, fmt: (p) => (p.pos === "PK" ? "K" : esc(p.pos)) });
  // Impact, WPA, Value, EPA per play, and plays lead; the counting stats follow in their own order
  const lead = ["_imp", "wpa", "_val", "_pp", "_n"], rank = ([k]) => { const i = lead.findIndex((x) => k.endsWith(x)); return i < 0 ? 9 : i; };
  const stat = K ? V.cols.filter(([k]) => k === V.sort && (k.endsWith("_imp") || k === "wpa")) : V.cols.slice().sort((x, y) => rank(x) - rank(y));
  stat.forEach(([k, label, dg, signed, title]) => {
    const dist = rows.map((r) => r[k]).filter(isNum);
    cols.push({ k, label, title: isPost() ? postDef(title) : title, fmt: (p) => !isNum(p[k]) ? `<span class="faint">–</span>` : signed ? `<span class="heat" style="${heat(pctRank(dist, p[k]))}">${sgn(p[k], dg)}</span>` : fmt(p[k], dg) });
  });
  if (K) KCOLS.filter(([k]) => RATED(PF.view) || k !== "k_score").forEach(([k, label, title]) => cols.push({ k, label, title,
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

// The player's own page leads with the site's estimates: this season's Impact and WPA, then Value, Impact, and
// WPA by season with a career line. Box scores, which are easy to find elsewhere, fold away below.
const ROLE = { db: ["Passing", "qb", "QBs", "dropbacks"], rush: ["Rushing", "rb", "backs", "runs"], tgt: ["Receiving", "rec", "receivers", "targets"] };
const WNOUN = { qb: "QBs", rb: "backs", rec: "receivers", ol: "linemen", K: "kickers", P: "punters" };
async function viewPlayer(teamSlug, _, pid) {
  const [d, all] = await Promise.all([get(`players/${teamSlug}.json`), get("players.json")]);
  const p = d.players[pid];
  if (!p) { app.innerHTML = `<div class="card">Player not found on this roster. <a href="${href("players")}">All players</a></div>`; return; }
  const cur = all.players.find((x) => x.id === pid);
  const team = TEAMS[d.team];
  const bio = [p.pos, p.jersey ? `#${p.jersey}` : null, p.height, p.weight, isNum(p.age) ? `age ${p.age}` : null, isNum(p.exp) ? `${p.exp ? p.exp + " yrs" : "rookie"}` : null, p.college].filter(Boolean).map(esc).join(" · ");
  // the tables' part of the career: the regular season, or in the NFL the postseason
  let C = p.career, T = p.total || null, post = false;
  const has = (k) => C.some((r) => isNum(r[k]));
  const cell = (v, dg) => (typeof dg === "string" ? sgn(v, Number(dg.slice(1))) : fmt(v, dg));
  const def = (t) => (post ? postDef(t) : t);
  // one season table: a row per season and team with any of the keys, then the career line when given
  const block = (title, keys, total) => {
    const ks = keys.filter(([k]) => has(k));
    if (!ks.length) return "";
    const rows = C.filter((r) => ks.some(([k]) => isNum(r[k])));
    const foot = total ? `<tr class="total"><td class="l">Career</td><td class="l"></td><td>${total.g}</td>${ks.map(([k, , dg]) => `<td class="num">${isNum(total[k]) ? cell(total[k], dg) : ""}</td>`).join("")}</tr>` : "";
    return `<div class="section card flush"><div style="padding:16px 20px 6px"><h2>${title}</h2></div><div class="tbl-wrap"><table class="career"><thead><tr><th class="l nosort">Season</th><th class="l nosort">Team</th><th class="nosort">G</th>${ks.map(([k, l, , t]) => `<th class="nosort" title="${esc(def(t || PDEF[k] || ""))}">${l}</th>`).join("")}</tr></thead>
        <tbody>${rows.map((r) => `<tr><td class="l">${r.season}</td><td class="l">${TEAMS[r.team] ? teamLink(r.team) : esc(r.team || "")}</td><td>${r.g}</td>${ks.map(([k, , dg]) => `<td class="num">${cell(r[k], dg)}</td>`).join("")}</tr>`).join("")}${foot}</tbody></table></div></div>`;
  };
  // Value tables: defense first for a defender, otherwise the roles by career plays
  const tot = (k) => (T && T[k]) || C.reduce((a, r) => a + (r[k] || 0), 0);
  const value = {
    db: [["db_n", "Dropbacks", 0], ["db_val", "Value", "s3"], ["db_imp", "Impact", "s2"]],
    rush: [["rush_n", "Runs", 0], ["rush_val", "Value", "s3"], ["rush_imp", "Impact", "s2"]],
    tgt: [["tgt_n", "Targets", 0], ["tgt_val", "Value", "s3"], ["tgt_imp", "Impact", "s2"]] };
  // a role with a handful of career plays (a running back's trick-play pass) gets no table, unless it's all a skill
  // player has; a lineman's or defender's stray carry never does when there's a WPA to show instead
  const pickRoles = () => {
    const roles = Object.keys(ROLE).filter((k) => has(k + "_n")).sort((a, b) => tot(b + "_n") - tot(a + "_n"));
    const skill = ["QB", "RB", "FB", "WR", "TE"].includes(p.pos) || !has("wpa");
    return roles.filter((k, i) => (i === 0 && skill) || tot(k + "_n") >= 20);
  };
  const roles = pickRoles();
  // every table for the part of the career in C and T, box scores folded away
  const tables = () => {
    // the postseason has the regular season's tables, so a handful of plays there still counts
    const shown = roles.length ? roles.filter((k) => has(k + "_n")) : pickRoles();
    // the games a defender is graded on, when the play-by-play skipped some of the games played
    const dg = C.some((r) => isNum(r.def_g) && r.def_g !== r.g) ? [["def_g", "Graded", 0]] : [];
    // WPA covers everything the player does, so it's a column in the first table only, or its own table for a lineman
    const W = ["wpa", "WPA", "s2"], isD = has("def_val");
    const dval = block("Defensive value", [...dg, ["def_val", "Value", 2], ["def_imp", "Impact", "s2"], W, ["def_epa", "EPA", 1, "Total points credited for the plays the player made."]], isD ? T : null);
    const vals = isD || shown.length ? `${isD ? dval : ""}${shown.map((k, i) => block(`${ROLE[k][0]} value`, i || isD ? value[k] : [...value[k], W], T)).join("")}`
      : block("Value", [["snaps", "Snaps", 0], W], T);
    // what the numbers mean, for the tables shown
    const pull = (what, to) => (post ? "It starts from the player's regular-season Value." : `Until a player has enough ${what}, it's pulled toward ${to}.`);
    const note = [shown.length ? `Value is expected points added (EPA) per play, ${AVG}. ${pull("plays", "a little below average")} Impact is points per game over a typical backup.` : "",
      isD ? `A defender's Value is points per game from the plays the player is credited with, pulled toward ${post ? "the player's regular-season Value" : "a below-average regular"}. Impact is Value minus what a below-average regular at the same position makes.` : "",
      has("wpa") ? "WPA is wins above an average player at the position, from every play the player was on the field for. It starts in 2013." : ""].filter(Boolean).join(" ");
    const box = [block("Passing", [["pass_cmp", "Cmp", 0], ["pass_att", "Att", 0], ["pass_yds", "Yds", 0], ["pass_td", "TD", 0], ["pass_int", "Int", 0], ["sacked", "Sk", 0]]),
      block("Rushing", [["rush_att", "Att", 0], ["rush_yds", "Yds", 0], ["rush_td", "TD", 0]]),
      block("Receiving", [["targets", "Tgt", 0], ["rec", "Rec", 0], ["rec_yds", "Yds", 0], ["rec_td", "TD", 0]]),
      block("Defense", [["tackles", "Tkl", 0], ["sacks", "Sacks", 1], ["tfl", "TFL", 0], ["ints", "Int", 0], ["pd", "PD", 0]]),
      block("Kicking", [["fgm", "FGM", 0], ["fga", "FGA", 0]])].join("");
    return `${vals}${note ? `<p class="note">${note}</p>` : ""}${box ? `<details class="section fold"><summary>Box scores by season</summary>${box}</details>` : ""}`;
  };
  // this season's tiles, each ranked among the players its Players tab shows by default, at the same level in college
  const lvl = (x) => (CFB ? (TEAMS[x.team] || {}).conf : null);
  const rankIn = (k, inPop) => {
    if (!cur || !isNum(cur[k]) || !inPop(cur)) return null;
    const pop = all.players.filter((x) => inPop(x) && isNum(x[k]) && lvl(x) === lvl(cur));
    return `${ord(1 + pop.filter((x) => x[k] > cur[k]).length)} of ${pop.length}`;
  };
  const onTab = (v) => (x) => enough(PV[v], x) && (!PV[v].pos || PV[v].pos.includes(x.pos));
  const tile = (title, k, v, r) => `<div class="tile" title="${esc(title)}"><span class="k">${k}</span><span class="v num">${v}</span><span class="r">${r}</span></div>`;
  const tl = [];
  if (cur) for (const k of roles.filter((k) => cur[k + "_n"])) {
    const [name, tab, noun, plays] = ROLE[k], rk = rankIn(k + "_imp", onTab(tab));
    tl.push(tile(`${all.season} Impact: ${IMP(plays)} Value, EPA per play against average with the opponents taken out, is ${sgn(cur[k + "_val"], 3)} on ${cur[k + "_n"]} ${plays}.`,
      `${name} impact`, sgn(cur[k + "_imp"], 2), `pts/g · ${rk ? `${rk} ${CFB ? `${lvl(cur)} ` : ""}${noun}` : `${cur[k + "_n"]} ${plays}`}`));
  }
  if (cur && isNum(cur.def_imp)) {
    const g = PV.def.grp.find(([, , ps]) => ps.includes(cur.pos)), rk = rankIn("def_imp", (x) => enough(PV.def, x) && (!g || g[2].includes(x.pos)));
    tl.push(tile(`${all.season} Impact: ${PDEF.def_imp} Value, points per game from the plays the player made, is ${fmt(cur.def_val, 2)}. It can't see coverage or blocking.`,
      "Defensive impact", sgn(cur.def_imp, 2), `pts/g · ${rk ? `${rk}${g ? ` ${g[1]}s` : ""}` : `${cur.def_g} games`}`));
  }
  if (cur && isNum(cur.wpa)) {
    // ranked on the player's tab, and within the position group on a tab that mixes unlike jobs
    const v = cur.pos === "QB" ? "qb" : Object.keys(PV).find((k) => (PV[k].pos || (PV[k].grp || []).flatMap((g) => g[2])).includes(cur.pos));
    const g = v === "def" || v === "k" ? PV[v].grp.find((x) => x[2].includes(cur.pos)) : null;
    const rk = v && rankIn("wpa", (x) => onTab(v)(x) && (!g || g[2].includes(x.pos)));
    const noun = WNOUN[g ? g[0] : v] || (g && `${g[1]}s`);
    tl.push(tile(`${all.season} ${WPA}`, "WPA", sgn(cur.wpa, 2), `wins · ${rk ? `${rk} ${noun}` : `${fmt(cur.snaps, 0)} snaps`}`));
  }
  // contract (NFL): pay per year and seasons left, then the deal rating with the ranks behind it
  const kd = cur && isNum(cur.k_score) ? deal(cur.k_score) : null;
  if (cur && isNum(cur.apy)) {
    tl.push(`<div class="tile" title="${esc(KCOLS[0][2])}"><span class="k">Contract</span><span class="v num">${money(cur.apy)}</span><span class="r">per year · ${cur.yrs} ${cur.yrs === 1 ? "season" : "seasons"} left</span></div>`);
    if (kd) tl.push(`<div class="tile" title="${esc(KCOLS[2][2])}"><span class="k">Deal</span><span class="v kd${kd[2]}">${kd[1]}</span><span class="r">${esc(ranks(cur))}</span></div>`);
  }
  app.innerHTML = `
      <div class="card"><div class="team-hero">${p.headshot ? `<img class="logo lg" style="border-radius:50%;object-fit:cover;background:var(--surface-2)" src="${esc(p.headshot)}" alt="" onerror="this.style.visibility='hidden'">` : logo(team, "lg")}
        <div class="meta"><h1>${esc(p.name)}</h1><div class="badges">${teamLink(d.team, team)}<span class="muted small">${bio}</span>${p.status && p.status !== "Active" ? `<span class="pill bad">${esc(p.status)}</span>` : ""}</div></div></div></div>
      ${tl.length ? `<div class="section tiles">${tl.join("")}</div>` : ""}
      ${p.post ? `<div class="section controls" style="margin-bottom:0">${seg("cphase", PHASES, "reg")}</div>` : ""}<div id="ptables">${tables()}</div>`;
  if (p.post) onSeg("cphase", (v) => {
    post = v === "post";
    [C, T] = post ? [p.post, p.post_total] : [p.career, p.total];
    const open = ($("#ptables details") || {}).open;
    $("#ptables").innerHTML = tables();
    if (open && $("#ptables details")) $("#ptables details").open = true;
  });
}

export { playerHref, playerLink, playerCell, viewPlayers, viewPlayer };
