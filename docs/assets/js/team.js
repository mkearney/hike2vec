// A team's own page.

import { $, esc, isNum, fmt, sgn, pct, ord, slugify, pctRank } from "./util.js";
import { app, CFB, REG_WEEKS, href } from "./league.js";
import { logo, tcOf } from "./colors.js";
import { showTip, hideTip } from "./tooltip.js";
import { get, rec, TEAMS, RATINGS, STYLE, style, liveOK, arch, teamLink, LAB_ICON, labHref } from "./data.js";
import { playerLink } from "./players.js";
import { fieldRow } from "./field.js";

// ================================================================ TEAM
function lineChart(el, pts, color, label) {
  if (pts.length < 2) { el.innerHTML = `<p class="faint small">Not enough games yet.</p>`; return; }
  const W = 560, H = 210, P = { l: 34, r: 14, t: 14, b: 24 };
  const ys = pts.map((p) => p.y);
  let lo = Math.min(...ys, 0), hi = Math.max(...ys, 0);
  const pad = Math.max(1.5, (hi - lo) * 0.15); lo -= pad; hi += pad;
  const x = (i) => P.l + (i / (pts.length - 1)) * (W - P.l - P.r);
  const y = (v) => P.t + (1 - (v - lo) / (hi - lo)) * (H - P.t - P.b);
  const path = pts.map((p, i) => `${i ? "L" : "M"}${x(i).toFixed(1)},${y(p.y).toFixed(1)}`).join("");
  let grid = "";
  for (let i = 0; i <= 4; i++) {
    const v = lo + ((hi - lo) * i) / 4;
    grid += `<line class="grid-line" x1="${P.l}" x2="${W - P.r}" y1="${y(v)}" y2="${y(v)}"/><text x="${P.l - 6}" y="${y(v) + 3}" text-anchor="end">${v.toFixed(0)}</text>`;
  }
  grid += `<line class="grid-line" x1="${P.l}" x2="${W - P.r}" y1="${y(0)}" y2="${y(0)}" style="stroke:var(--text-3);stroke-dasharray:3 3"/>`;
  const labels = [0, Math.floor(pts.length / 2), pts.length - 1].map((i) => `<text x="${x(i)}" y="${H - 6}" text-anchor="middle">${esc(pts[i].x)}</text>`).join("");
  const last = pts[pts.length - 1];
  el.innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(label)}">
      ${grid}<path d="${path}" fill="none" stroke="${color}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>
      <line class="hover-line" id="hl" x1="0" x2="0" y1="${P.t}" y2="${H - P.b}" style="display:none"/>
      <circle id="hd" r="4" fill="${color}" stroke="var(--surface)" stroke-width="2" style="display:none"/>
      <circle cx="${x(pts.length - 1)}" cy="${y(last.y)}" r="4" fill="${color}" stroke="var(--surface)" stroke-width="2"/>${labels}
      <text x="${x(pts.length - 1) - 8}" y="${y(last.y) - 9}" text-anchor="end" style="fill:var(--text);font-weight:600">${sgn(last.y)}</text>
      <rect x="${P.l}" y="0" width="${W - P.l - P.r}" height="${H}" fill="transparent" id="hz"/></svg>`;
  const svg = $("svg", el), hz = $("#hz", el), hl = $("#hl", el), hd = $("#hd", el);
  hz.addEventListener("mousemove", (e) => {
    const b = svg.getBoundingClientRect();
    const fx = ((e.clientX - b.left) / b.width) * W;
    const i = Math.max(0, Math.min(pts.length - 1, Math.round(((fx - P.l) / (W - P.l - P.r)) * (pts.length - 1))));
    hl.setAttribute("x1", x(i)); hl.setAttribute("x2", x(i)); hl.style.display = "";
    hd.setAttribute("cx", x(i)); hd.setAttribute("cy", y(pts[i].y)); hd.style.display = "";
    showTip(`<b>${esc(pts[i].x)}</b><br>${esc(label)}: ${sgn(pts[i].y)}`, e);
  });
  hz.addEventListener("mouseleave", () => { hl.style.display = hd.style.display = "none"; hideTip(); });
}
// Each end of the field, one stat per strip. The ball drives from the left goal line toward the right end zone,
// further for a better rank. s: 1 when a higher number is better, -1 when lower is.
const ENDS = {
  offense: [["Scoring", "off", 1], ["Passing", "pass_o", 1], ["Running", "rush_o", 1], ["Play success", "sr_o", 1]],
  defense: [["Scoring", "def", -1], ["Passing", "pass_d", -1], ["Running", "rush_d", -1], ["Play success", "sr_d", -1]],
};
const END_UNIT = { pass_o: "EPA per dropback", pass_d: "EPA per dropback", rush_o: "EPA per run", rush_d: "EPA per run" };
function endCard(t, all, side) {
  const rows = ENDS[side].map(([lab, k, s]) => {
    if (!isNum(t[k])) return "";
    const vals = all.map((x) => x[k]).filter(isNum), p = pctRank(vals, t[k]);
    const rank = 1 + vals.filter((x) => s * (x - t[k]) > 0).length;
    const v = k === "off" || k === "def" ? `${fmt(t[k])} points per game` : k.startsWith("sr") ? `Success rate ${sgn(100 * t[k])} points vs average` : `${sgn(t[k], 3)} ${END_UNIT[k]}`;
    return fieldRow(lab, s > 0 ? p : 1 - p, `#${rank}`, `${v}, ${ord(rank)} of ${vals.length}`);
  }).join("");
  return `<div class="card fd-card fd-one"><h2>${side === "offense" ? "Offense" : "Defense"}</h2>${rows}</div>`;
}
// a game to come shows the forecast as a spread, the betting way: −7 means this team by 7
const gameLine = (g, me) => {
  const home = g.home === me, opp = home ? g.away : g.home;
  const where = g.neutral ? "N" : home ? "vs" : "@";
  const p = home ? g.p_home : 1 - g.p_home, m = home ? g.margin : -g.margin;
  // a game to come: the win chance opens it in Matchups, this team as Team A
  let res = TEAMS[opp] ? `<a class="lab-link" href="${labHref(me, opp, g.neutral ? "n" : home ? "a" : "b", g.stype === 3)}" title="Open this game in Matchups" aria-label="${esc(`${pct(p)} to win. Open this game in Matchups.`)}">${pct(p)}${LAB_ICON}</a>`
    : `<span class="muted">${pct(p)}</span>`;
  if (isNum(g.home_pts)) {
    const a = home ? g.home_pts : g.away_pts, b = home ? g.away_pts : g.home_pts;
    res = `<span class="${a > b ? "pos" : a < b ? "neg" : ""}"><b>${a > b ? "W" : a < b ? "L" : "T"}</b> ${a}-${b}${g.ot ? " OT" : ""}</span>`;
    if (g.id && liveOK(g)) res = `<a class="game-a" href="${href("game", esc(g.id))}" title="Open the game: win probability and every play">${res}</a>`;
  }
  return `<tr><td class="l faint">${esc(g.label.replace("Week ", "Wk "))}</td><td class="l faint">${where}</td><td class="l">${TEAMS[opp] ? teamLink(opp) : esc(opp)}</td>
      <td>${res}</td><td class="hide-sm faint small">${isNum(g.home_pts) ? `pre-game ${pct(p)}` : sgn(-m)}</td></tr>`;
};
async function viewTeam(slug) {
  await style();
  const name = Object.keys(TEAMS).find((n) => slugify(n) === slug);
  if (!name) { app.innerHTML = `<div class="card">Team not found. <a href="${href("ratings")}">All teams</a></div>`; return; }
  const t = TEAMS[name];
  const d = await get(`teams/${slug}.json`);
  const all = RATINGS.teams;
  const rk = (k, inv = false) => { const v = all.map((x) => x[k]).filter(isNum).sort((a, b) => (inv ? a - b : b - a)); return v.indexOf(t[k]) + 1; };
  const stat = (k, v, r, tip) => `<div class="tile"${tip ? ` title="${tip}"` : ""}><span class="k">${k}</span><span class="v num">${v}</span><span class="r">${r}</span></div>`;
  const tiles = [
    stat("Power", sgn(t.power), `#${t.rank}`, "Points per game better than an average team"), stat("Offense", fmt(t.off), `#${rk("off")}`, "Points per game, adjusted for opponents"),
    stat("Defense", fmt(t.def), `#${rk("def", true)}`, "Points per game allowed, adjusted for opponents"), stat("Schedule", sgn(t.sos), `#${rk("sos")} hardest`, "The average Power of the opponents"),
    stat("Projected wins", isNum(t.proj_w) ? fmt(t.proj_w) : "–", `${rec(t)} now`),
    CFB ? stat("CFP", t.conf === "FBS" ? pct(t.p_playoffs) : "–", t.conf === "FBS" ? `title game ${pct(t.p_sb)} · win ${pct(t.p_champ, 1)}` : "Not eligible")
      : stat("Playoffs", pct(t.p_playoffs), `Super Bowl ${pct(t.p_sb)} · win ${pct(t.p_champ, 1)}`),
  ].join("");
  const qbChip = (who, st) => `<span class="pill bad">${esc(who)} · ${esc(st)}</span>`;
  const qbBits = [];
  if (t.qb_changed && t.qb_usual) qbBits.push(/^no longer/.test(t.qb_usual_status || "") ? qbChip(t.qb_usual, "off the roster")
    : t.qb_usual_status && t.qb_usual_status !== "Active" ? qbChip(t.qb_usual, t.qb_usual_status) : `<span class="pill">${esc(t.qb_usual)} started the last game</span>`);
  if (t.qb_reg) qbBits.push(`${qbChip(t.qb_reg, t.qb_reg_status || "Injured")}<span title="How fast injured starters have come back since 2008. The playoff odds play out both.">${pct(t.qb_reg_next)} back next game · ${pct(t.qb_reg_po)} by the playoffs</span>`);
  else if (isNum(t.qb_p) && t.qb_alt) {
    const q = t.qb_status === "Questionable";
    qbBits.push(`${qbChip(q ? t.qb : t.qb_alt, "Questionable")}<span title="How often ${q ? "starters" : "regulars coming back"} listed Questionable have started since 2016. The next game is priced with both quarterbacks.">${pct(q ? t.qb_p : 1 - t.qb_p)} to start</span>`);
  }
  const qbNote = t.qb ? `<div class="qb-strip"><span class="k">Quarterback</span><b>${esc(t.qb)}</b><span class="num" title="EPA per dropback vs an average starter">${sgn(t.qb_val, 3)} EPA/db</span>${Math.abs(t.qb_pts || 0) >= 0.3 ? `<span class="num" title="Points per game vs the team's recent starters">${sgn(t.qb_pts)} pts vs recent starters</span>` : ""}${qbBits.join("")}</div>` : "";
  const sched = d.schedule.map((g) => gameLine(g, name)).join("");
  // a player's main role is the one with the most Impact; the list runs from the most Impact down
  const mainRole = (p) => ["db", "rush", "tgt"].filter((k) => p[k + "_n"]).sort((a, b) => (p[b + "_imp"] ?? -9) - (p[a + "_imp"] ?? -9))[0];
  const pl = d.players.filter((p) => (p.db_n || 0) + (p.rush_n || 0) + (p.tgt_n || 0) >= 10)
    .sort((a, b) => (b[mainRole(b) + "_imp"] ?? -9) - (a[mainRole(a) + "_imp"] ?? -9)).slice(0, 14).map((p) => {
    const best = mainRole(p);
    const role = { db: "dropbacks", rush: "runs", tgt: "targets" }[best];
    return `<tr><td class="l">${playerLink(p, slug)}</td><td class="faint">${esc(p.pos || "")}</td><td class="num">${p[best + "_n"]} ${role}</td>
        <td class="num">${sgn(p[best + "_val"], 3)}</td><td class="num"><b>${sgn(p[best + "_imp"], 2)}</b></td></tr>`;
  }).join("");
  const hist = d.history.slice().reverse().map((h) => `<tr><td class="l">${h.season}</td><td>${rec(h)}</td><td class="num">${sgn(h.net)}</td><td class="num hide-sm">${sgn(h.epa_net, 3)}</td><td class="l faint">${esc(h.post || "")}</td></tr>`).join("");
  const inj = d.injuries.filter((i) => i.status && i.status !== "Active").map((i) => `<li${i.detail ? ` title="${esc(i.detail)}"` : ""}><b>${esc(i.player)}</b> <span class="faint">${esc(i.pos || "")}</span> <span class="pill bad">${esc(i.status)}</span></li>`).join("");
  app.innerHTML = `
      <div class="card team-card" data-tc="${esc(tcOf(t))}">
        <div class="team-hero">${logo(t, "lg")}<div class="meta"><h1>${esc(t.name)}</h1>
          <div class="badges"><span class="pill acc">#${t.rank} Power</span>${isNum(t.rank_cfp) ? `<span class="pill acc">CFP #${t.rank_cfp}</span>` : ""}<span class="pill">${esc(CFB ? `${t.div} · ${t.conf}` : t.div)}</span><span class="pill">${rec(t)}</span>
          ${isNum(t.off_arch) && STYLE ? `<span class="tag o" title="${esc(arch("offense", t.off_arch).desc)}">${esc(arch("offense", t.off_arch).name)}</span><span class="tag d" title="${esc(arch("defense", t.def_arch).desc)}">${esc(arch("defense", t.def_arch).name)}</span>` : ""}</div></div>
          <a class="lab-a" href="${href("matchup")}?a=${encodeURIComponent(name)}">${LAB_ICON}Open in Matchups →</a></div>
      </div>
      <div class="section">${qbNote}<div class="tiles">${tiles}</div></div>
      <div class="section grid g2 top" data-tc="${esc(tcOf(t))}">${endCard(t, all, "offense")}${endCard(t, all, "defense")}</div>
      <div class="section grid g2 top">
        <div class="card"><h2 title="Power before each week's games, from what was known then">Power through the season</h2><div class="chart" id="hist" data-tc="${esc(tcOf(t))}"></div></div>
        <div class="card flush"><div style="padding:16px 20px 6px"><h2>Schedule</h2></div>
          <div class="tbl-wrap"><table><tbody>${sched}</tbody></table></div></div>
      </div>
      <div class="section grid g2 top">
        <div class="card flush"><div style="padding:16px 20px 6px"><h2>Skill players <a class="small" style="font-weight:500" href="${href("players")}?team=${encodeURIComponent(name)}">all players →</a></h2></div>
          <div class="tbl-wrap"><table><thead><tr><th class="l nosort">Player</th><th class="nosort" title="Position.">Pos</th><th class="nosort" title="Plays in the player's main role: dropbacks, designed runs, or targets.">Plays</th><th class="nosort" title="Expected points added per play in the player's main role, compared with what an average ${CFB ? "team at the same level (FBS or FCS)" : "offense"} gets from the same defenses.">Value</th><th class="nosort" title="Points per game the player adds over a typical backup in that role.">Impact</th></tr></thead><tbody>${pl}</tbody></table></div></div>
        <div class="card flush"><div style="padding:16px 20px 6px"><h2>Seasons</h2></div>
          <div class="tbl-wrap"><table><thead><tr><th class="l nosort">Season</th><th class="nosort" title="Wins and losses.">W-L</th><th class="nosort" title="Adjusted points per game, offense minus defense, at the end of the season.">Net</th><th class="nosort hide-sm" title="Expected points added per play on offense minus per play allowed on defense.">EPA net</th><th class="l nosort">Postseason</th></tr></thead><tbody>${hist}</tbody></table></div></div>
      </div>
      ${inj ? `<div class="section card"><h2>${CFB ? "Availability report" : "Injury report"}</h2><ul class="clean arrow">${inj}</ul></div>` : ""}`;
  lineChart($("#hist"), d.power.map(([w, p]) => ({ x: w <= REG_WEEKS ? `Wk ${w}` : "Now", y: p })), "var(--tc, var(--accent))", "Power");
}

export { viewTeam };
