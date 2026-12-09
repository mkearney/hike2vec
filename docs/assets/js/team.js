// A team's own page.

import { $, esc, isNum, fmt, sgn, pct, ord, slugify, Phi, pctRank } from "./util.js";
import { app, CFB, REG_WEEKS } from "./league.js";
import { logo, tcOf } from "./colors.js";
import { showTip, hideTip } from "./tooltip.js";
import { get, rec, TEAMS, RATINGS, STYLE, style, liveOK, arch, teamLink, LAB_ICON, labHref } from "./data.js";
import { playerLink } from "./players.js";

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
function slider(name, score, lo, hi, p) {
  const pos = Phi(score) * 100;
  return `<div class="slider"><div class="lab"><b>${esc(name)}</b><span class="pct num">${ord(p * 100)} pct</span></div>
      <div class="track"><span class="mid"></span><span class="pt" style="left:${pos.toFixed(1)}%"></span></div>
      <div class="poles"><span>${esc(lo)}</span><span>${esc(hi)}</span></div></div>`;
}
function idCards(ident, season) {
  if (!STYLE || !ident) return "";
  const all = STYLE.seasons[season] || [];
  const card = (blk, lab, key, ai, c) => {
    const a = arch(blk, ai), N = STYLE.names[blk];
    const sl = N.dims.map((d, k) => {
      const vals = all.map((x) => x[key][k]);
      return slider(d.name, ident[key][k], d.lo, d.hi, pctRank(vals, ident[key][k]) ?? 0.5);
    }).join("");
    return `<div class="card"><div class="id-card" style="--c:${c};margin-bottom:14px"><div class="kind">${lab} identity</div><div class="arch">${esc(a.name)}</div><p class="desc">${esc(a.desc)}</p></div>
        <div class="sliders">${sl}</div></div>`;
  };
  return `<div class="section grid g2">${card("offense", "Offense", "off", ident.oa, "var(--hot)")}${card("defense", "Defense", "def", ident.da, "var(--accent)")}</div>`;
}
const gameLine = (g, me) => {
  const home = g.home === me, opp = home ? g.away : g.home;
  const where = g.neutral ? "N" : home ? "vs" : "@";
  const p = home ? g.p_home : 1 - g.p_home, m = home ? g.margin : -g.margin;
  // a game to come: the win chance opens it in the Matchup Lab, this team as Team A
  let res = TEAMS[opp] ? `<a class="lab-link" href="${labHref(me, opp, g.neutral ? "n" : home ? "a" : "b", g.stype === 3)}" title="Open this game in the Matchup Lab" aria-label="${esc(`${pct(p)} to win. Open this game in the Matchup Lab.`)}">${pct(p)}${LAB_ICON}</a>`
    : `<span class="muted">${pct(p)}</span>`;
  if (isNum(g.home_pts)) {
    const a = home ? g.home_pts : g.away_pts, b = home ? g.away_pts : g.home_pts;
    res = `<span class="${a > b ? "pos" : a < b ? "neg" : ""}"><b>${a > b ? "W" : a < b ? "L" : "T"}</b> ${a}-${b}${g.ot ? " OT" : ""}</span>`;
    if (g.id && liveOK(g)) res = `<a class="game-a" href="#/game/${esc(g.id)}" title="Open the game: win probability and every play">${res}</a>`;
  }
  return `<tr><td class="l faint">${esc(g.label.replace("Week ", "Wk "))}</td><td class="l faint">${where}</td><td class="l">${TEAMS[opp] ? teamLink(opp) : esc(opp)}</td>
      <td>${res}</td><td class="hide-sm faint small">${isNum(g.home_pts) ? `pre-game ${pct(p)}` : sgn(m)}</td></tr>`;
};
async function viewTeam(slug) {
  await style();
  const name = Object.keys(TEAMS).find((n) => slugify(n) === slug);
  if (!name) { app.innerHTML = `<div class="card">Team not found. <a href="#/ratings">All teams</a></div>`; return; }
  const t = TEAMS[name];
  const d = await get(`teams/${slug}.json`);
  const all = RATINGS.teams;
  const rk = (k, inv = false) => { const v = all.map((x) => x[k]).filter(isNum).sort((a, b) => (inv ? a - b : b - a)); return v.indexOf(t[k]) + 1; };
  const stat = (k, v, r) => `<div class="tile"><span class="k">${k}</span><span class="v num">${v}</span><span class="r">${r}</span></div>`;
  const tiles = [
    stat("Power", sgn(t.power), `#${t.rank} · pts vs avg team`), stat("Adj. offense", fmt(t.off), `#${rk("off")} · pts/game`),
    stat("Adj. defense", fmt(t.def), `#${rk("def", true)} · pts/game allowed`), stat("EPA/play, offense", sgn(t.epa_o, 3), `#${rk("epa_o")}`),
    stat("EPA/play, defense", sgn(t.epa_d, 3), `#${rk("epa_d", true)} · lower is better`), stat("Schedule", sgn(t.sos), `#${rk("sos")} hardest`),
    stat("Projected wins", isNum(t.proj_w) ? fmt(t.proj_w) : "–", `${rec(t)} now`),
    CFB ? stat("CFP", t.conf === "FBS" ? pct(t.p_playoffs) : "–", t.conf === "FBS" ? `title game ${pct(t.p_sb)} · win ${pct(t.p_champ, 1)}` : "FCS teams aren't eligible")
      : stat("Playoffs", pct(t.p_playoffs), `Super Bowl ${pct(t.p_sb)} · win ${pct(t.p_champ, 1)}`),
  ].join("");
  const qbNote = t.qb ? `<div class="notice"><b>Quarterback:</b> ${esc(t.qb)} is the expected starter${t.qb_changed && t.qb_usual ? ` (${esc(t.qb_usual)} ${/^no longer/.test(t.qb_usual_status || "") ? "is no longer on the roster" : t.qb_usual_status && t.qb_usual_status !== "Active" ? `is listed ${esc(t.qb_usual_status)}` : "started the last game"})` : ""}.${isNum(t.qb_p) && t.qb_alt ? ` ${t.qb_status === "Questionable" ? `${esc(t.qb)} is listed Questionable, and starters listed Questionable have started ${pct(t.qb_p)} of the time since 2016` : `${esc(t.qb_alt)} is listed Questionable, and regulars coming back with that listing have started ${pct(1 - t.qb_p)} of the time since 2016`}, so the next game is priced with ${esc(t.qb)} at ${pct(t.qb_p)} and ${esc(t.qb_alt)} at ${pct(1 - t.qb_p)}.` : ""} The expected starter's value is ${sgn(t.qb_val, 3)} EPA per dropback vs an average starter${Math.abs(t.qb_pts || 0) >= 0.3 ? `, ${sgn(t.qb_pts)} points per game vs the team's recent starters` : ""}.${t.qb_reg ? ` ${esc(t.qb_reg)} (listed ${esc(t.qb_reg_status || "injured")}) has a ${pct(t.qb_reg_next)} chance to be back for the next game and ${pct(t.qb_reg_po)} by the playoffs, going by how fast injured starters have come back since 2008. The playoff odds play out both.` : ""}</div>` : "";
  const sched = d.schedule.map((g) => gameLine(g, name)).join("");
  const pl = d.players.filter((p) => (p.db_n || 0) + (p.rush_n || 0) + (p.tgt_n || 0) >= 10).slice(0, 14).map((p) => {
    const best = ["db", "rush", "tgt"].filter((k) => p[k + "_n"]).sort((a, b) => (p[b + "_imp"] ?? -9) - (p[a + "_imp"] ?? -9))[0];
    const role = { db: "dropbacks", rush: "runs", tgt: "targets" }[best];
    return `<tr><td class="l">${playerLink(p, slug)}</td><td class="faint">${esc(p.pos || "")}</td><td class="num">${p[best + "_n"]} ${role}</td>
        <td class="num">${sgn(p[best + "_val"], 3)}</td><td class="num"><b>${sgn(p[best + "_imp"], 2)}</b></td></tr>`;
  }).join("");
  const hist = d.history.slice().reverse().map((h) => `<tr><td class="l">${h.season}</td><td>${rec(h)}</td><td class="num">${sgn(h.net)}</td><td class="num hide-sm">${sgn(h.epa_net, 3)}</td><td class="l faint">${esc(h.post || "")}</td></tr>`).join("");
  const inj = d.injuries.filter((i) => i.status && i.status !== "Active").map((i) => `<li><b>${esc(i.player)}</b> <span class="faint">${esc(i.pos || "")}</span> <span class="pill bad">${esc(i.status)}</span>${i.detail ? ` <span class="small muted">${esc(i.detail)}</span>` : ""}</li>`).join("");
  app.innerHTML = `
      <div class="card team-card" data-tc="${esc(tcOf(t))}">
        <div class="team-hero">${logo(t, "lg")}<div class="meta"><h1>${esc(t.name)}</h1>
          <div class="badges"><span class="pill acc">#${t.rank} Power</span>${isNum(t.rank_cfp) ? `<span class="pill acc">CFP #${t.rank_cfp}</span>` : ""}<span class="pill">${esc(CFB ? `${t.div} · ${t.conf}` : t.div)}</span><span class="pill">${rec(t)}</span>
          ${isNum(t.off_arch) && STYLE ? `<span class="tag o">${esc(arch("offense", t.off_arch).name)}</span><span class="tag d">${esc(arch("defense", t.def_arch).name)}</span>` : ""}</div></div>
          <a class="lab-a" href="#/matchup?a=${encodeURIComponent(name)}">${LAB_ICON}Open in Matchup Lab →</a></div>
      </div>
      <div class="section">${qbNote}<div class="tiles">${tiles}</div></div>
      <div class="section grid g2 top">
        <div class="card"><h2>Power through the season</h2><p class="note" style="margin-top:-4px">Power before each week's games, from what was known then.</p><div class="chart" id="hist" data-tc="${esc(tcOf(t))}"></div></div>
        <div class="card flush"><div style="padding:16px 20px 6px"><h2>Schedule</h2><p class="note" style="margin-top:-4px">Win probability for games to come; the forecast made before kickoff for games played.${d.schedule.some((g) => !isNum(g.home_pts)) ? " Each win probability opens that game in the Matchup Lab." : ""}</p></div>
          <div class="tbl-wrap"><table><tbody>${sched}</tbody></table></div></div>
      </div>
      ${idCards(d.identity, RATINGS.season)}
      <div class="section grid g2 top">
        <div class="card flush"><div style="padding:16px 20px 6px"><h2>Skill players <a class="small" style="font-weight:500" href="#/players?team=${encodeURIComponent(name)}">all players →</a></h2>
          <p class="note" style="margin-top:-4px">Value = EPA per play above the league average in the player's main role, shrunk toward a typical backup. Impact = points per game above that backup.</p></div>
          <div class="tbl-wrap"><table><thead><tr><th class="l nosort">Player</th><th class="nosort" title="Position.">Pos</th><th class="nosort" title="Plays in the player's main role: dropbacks, designed runs, or targets.">Plays</th><th class="nosort" title="Expected points added per play in the player's main role, compared with the league average.">Value</th><th class="nosort" title="Points per game the player adds over a typical backup in that role.">Impact</th></tr></thead><tbody>${pl}</tbody></table></div></div>
        <div class="card flush"><div style="padding:16px 20px 6px"><h2>Seasons</h2><p class="note" style="margin-top:-4px">Net = adjusted points per game (offense minus defense) at the end of each season.</p></div>
          <div class="tbl-wrap"><table><thead><tr><th class="l nosort">Season</th><th class="nosort" title="Wins and losses.">W-L</th><th class="nosort" title="Adjusted points per game, offense minus defense, at the end of the season.">Net</th><th class="nosort hide-sm" title="Expected points added per play on offense minus per play allowed on defense.">EPA net</th><th class="l nosort">Postseason</th></tr></thead><tbody>${hist}</tbody></table></div></div>
      </div>
      ${inj ? `<div class="section card"><h2>${CFB ? "Availability report" : "Injury report"}</h2><ul class="clean arrow">${inj}</ul><p class="note">Only the quarterback's status changes the forecast.</p></div>` : ""}`;
  lineChart($("#hist"), d.power.map(([w, p]) => ({ x: w <= REG_WEEKS ? `Wk ${w}` : "Now", y: p })), "var(--tc, var(--accent))", "Power");
}

export { viewTeam };
