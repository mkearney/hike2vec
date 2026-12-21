// Playoffs: the NFL bracket odds, or the College Football Playoff.

import { esc, isNum, fmt, pct, art, dateFmt, heat, stamp, go } from "./util.js";
import { app, href } from "./league.js";
import { seg, onSeg } from "./controls.js";
import { get, rec, TEAMS, RATINGS, teamLink } from "./data.js";

// ================================================================ PLAYOFFS
const SEEDC = ["#1c5cab", "#2a78d6", "#5598e6", "#86b6ef", "#e79a70", "#eb6834", "#c4521f"];
const SEEDC12 = ["#163f78", "#1c5cab", "#2a78d6", "#5598e6", "#86b6ef", "#a9cbf4", "#c3dbf7", "#dbe9fa", "#f3c7ae", "#e79a70", "#eb6834", "#c4521f"];
async function viewCFP(d, params) {
  const by = params.get("by") || "top";
  const T = Object.fromEntries(d.teams.map((t) => [t.team, t]));
  const header = `<tr><th class="l nosort">Team</th><th class="nosort l hide-sm" title="Conference.">Conf</th><th class="nosort" title="Wins and losses.">W-L</th><th class="nosort" title="The committee's latest ranking.">CFP</th>
      <th class="nosort" title="Projected wins before bowls, conference title game included. The small numbers are the 10th to 90th percentile.">Proj. W</th><th class="nosort l hide-sm" title="Chance of each seed, from the 1 seed (dark blue) to the 12 seed (orange). Seeds 1–4 get byes and 5–8 host.">Seed odds</th>
      <th class="nosort" title="Chance to win the conference.">Conf.</th><th class="nosort" title="Chance to make the 12-team playoff.">Playoff</th><th class="nosort hide-sm" title="Chance of a top-four seed and a first-round bye.">Bye</th><th class="nosort hide-sm" title="Chance to reach the quarterfinals.">QF</th>
      <th class="nosort hide-sm" title="Chance to reach the semifinals.">SF</th><th class="nosort" title="Chance to reach the title game.">Final</th><th class="nosort" title="Chance to win the national title.">Win</th></tr>`;
  const row = (t) => `<tr><td class="l">${teamLink(t.team)}</td><td class="l hide-sm faint small">${esc(t.conf || "")}</td><td class="faint">${rec(t)}</td><td>${isNum(t.rank_cfp) ? t.rank_cfp : `<span class="faint">–</span>`}</td>
      <td class="num">${fmt(t.proj_w)} <span class="faint small">${t.w_lo}–${t.w_hi}</span></td>
      <td class="l hide-sm"><div class="seedbar" title="${t.seeds.map((p, i) => `${i + 1}: ${pct(p)}`).join(" · ")}">${t.seeds.map((p, i) => `<i style="width:${p * 100}%;background:${SEEDC12[i]}"></i>`).join("")}</div></td>
      ${["p_conf", "p_cfp", "p_bye", "p_qf", "p_sf", "p_final", "p_champ"].map((k, i) => `<td class="num ${[2, 3, 4].includes(i) ? "hide-sm" : ""}"><span class="heat" style="${heat(t[k] > 0 ? 0.5 + t[k] / 2 : null)}">${pct(t[k], k === "p_champ" ? 1 : 0)}</span></td>`).join("")}</tr>`;
  const sortT = (a, b) => b.p_cfp - a.p_cfp || b.p_conf - a.p_conf || b.power - a.power;
  let tables;
  if (by === "conf") {
    const confs = [...new Set(d.teams.map((t) => t.conf))].sort((a, b) => (a === "Independent") - (b === "Independent") || a.localeCompare(b));
    tables = confs.map((c) => `<div class="section card flush"><div style="padding:14px 20px 4px"><h2>${esc(c)}</h2></div><div class="tbl-wrap"><table><thead>${header}</thead><tbody>${d.teams.filter((t) => t.conf === c).sort(sortT).map(row).join("")}</tbody></table></div></div>`).join("");
  } else {
    const top = d.teams.slice().sort(sortT).filter((t, i) => i < 25 || t.p_cfp >= 0.005);
    tables = `<div class="section card flush"><div style="padding:14px 20px 4px"><h2>Contenders</h2></div><div class="tbl-wrap"><table><thead>${header}</thead><tbody>${top.map(row).join("")}</tbody></table></div></div>`;
  }
  const seedRow = (n, i) => `<div class="seedrow"><span class="seed">${i + 1}</span><span>${teamLink(n)}</span><span class="faint small">${T[n] ? rec(T[n]) : ""}${T[n] && isNum(T[n].rank_cfp) ? ` · CFP #${T[n].rank_cfp}` : ""}${i < 4 ? " · bye" : i < 8 ? " · hosts" : ""}</span></div>`;
  const today = `<div class="grid g2"><div class="card"><h2>Seeds 1–6</h2><div class="seedlist">${d.today.slice(0, 6).map(seedRow).join("")}</div></div>
      <div class="card"><h2>Seeds 7–12</h2><div class="seedlist">${d.today.slice(6).map((n, i) => seedRow(n, i + 6)).join("")}</div></div></div>`;
  const post = d.post.length ? `<div class="section card"><h2>Playoff games</h2><div class="tbl-wrap"><table><tbody>${d.post.map((g) => `<tr><td class="l faint">${esc(g.round.replace("CFP ", ""))}</td><td class="l">${TEAMS[g.away] ? teamLink(g.away) : esc(g.away || "TBD")}</td><td>${isNum(g.away_pts) ? `${g.away_pts}-${g.home_pts}` : "vs"}</td><td class="l">${TEAMS[g.home] ? teamLink(g.home) : esc(g.home || "TBD")}</td><td class="faint small hide-sm">${esc((g.note || "").replace(/^College Football Playoff /, ""))}</td><td class="faint">${dateFmt(g.date)}</td></tr>`).join("")}</tbody></table></div></div>` : "";
  app.innerHTML = `
      <div class="page-head"><div class="title-row"><h1>${d.season} <span class="hide-sm">College Football Playoff</span><span class="sm-only">CFP</span></h1>
        ${stamp([`${d.n_sims.toLocaleString()} simulations`], RATINGS.updated)}</div>${art("arc")}</div>
      <div class="controls">${seg("by", [["top", "Contenders"], ["conf", "By conference"]], by)}</div>
      ${post}
      <div class="section"><h3>${d.official ? "The field" : "If the season ended today"}</h3>${today}</div>
      ${tables}
      <details class="section fold"><summary>How the odds work</summary><div class="prose" style="max-width:none"><p>The rest of the FBS season is played out with the game model, conference title games included. Each simulated season also nudges every team's strength by a random amount, sized by how unsure the ratings are. A resume score stands in for the committee: Power minus ${fmt(d.loss_pts, 2)} points per loss, the penalty that best matches ${d.ranking ? `the committee's latest ranking (${esc(d.ranking)})` : "how committees have ranked teams"}. The five best conference champions get in, and the next seven best teams fill the field. Teams are seeded in order, and the top four get byes. The FCS playoff isn't simulated.</p></div></details>`;
  onSeg("by", (v) => { go(`${href("playoffs")}?by=${v}`); });
}
async function viewPlayoffs(_, params) {
  const d = await get("playoffs.json");
  if (d.format === "cfp") return viewCFP(d, params);
  const by = params.get("by") || "conf";
  const T = Object.fromEntries(d.teams.map((t) => [t.team, t]));
  const header = `<tr><th class="l nosort">Team</th><th class="nosort" title="Wins and losses.">W-L</th><th class="nosort" title="Projected regular-season wins. The small numbers are the 10th to 90th percentile.">Proj. W</th><th class="nosort l hide-sm" title="Chance of each seed, from the 1 seed (dark blue) to the 7 seed (orange). Division winners get 1–4.">Seed odds</th>
      <th class="nosort" title="Chance to make the playoffs.">Playoffs</th><th class="nosort" title="Chance to win the division.">Division</th><th class="nosort hide-sm" title="Chance of the 1 seed, the only bye.">1 seed</th><th class="nosort hide-sm" title="Chance to reach the divisional round. The 1 seed gets there with its bye.">Div. round</th><th class="nosort hide-sm" title="Chance to reach the conference title game.">Conf. game</th><th class="nosort" title="Chance to reach the Super Bowl.">Super Bowl</th><th class="nosort" title="Chance to win the Super Bowl.">Win</th></tr>`;
  const row = (t) => `<tr><td class="l">${teamLink(t.team)}</td><td class="faint">${rec(t)}</td><td class="num">${fmt(t.proj_w)} <span class="faint small">${t.w_lo}–${t.w_hi}</span></td>
      <td class="l hide-sm"><div class="seedbar" title="${t.seeds.map((p, i) => `${i + 1}: ${pct(p)}`).join(" · ")}">${t.seeds.map((p, i) => `<i style="width:${p * 100}%;background:${SEEDC[i]}"></i>`).join("")}</div></td>
      ${["p_playoffs", "p_div", "p_bye", "p_r_div", "p_r_conf", "p_r_sb", "p_champ"].map((k, i) => `<td class="num ${[2, 3, 4].includes(i) ? "hide-sm" : ""}"><span class="heat" style="${heat(t[k] > 0 ? 0.5 + t[k] / 2 : null)}">${pct(t[k], k === "p_champ" ? 1 : 0)}</span></td>`).join("")}</tr>`;
  const groups = by === "div" ? Object.entries(d.divisions) : [["AFC", d.teams.filter((t) => t.conf === "AFC").map((t) => t.team)], ["NFC", d.teams.filter((t) => t.conf === "NFC").map((t) => t.team)]];
  const tables = groups.map(([g, names]) => {
    const rows = names.map((n) => T[n]).sort((a, b) => b.p_playoffs - a.p_playoffs || b.proj_w - a.proj_w);
    return `<div class="section card flush"><div style="padding:14px 20px 4px"><h2>${esc(g)}</h2></div><div class="tbl-wrap"><table><thead>${header}</thead><tbody>${rows.map(row).join("")}</tbody></table></div></div>`;
  }).join("");
  const today = Object.entries(d.today).map(([c, lst]) => `<div class="card"><h2>${c}</h2><div class="seedlist">${lst.map((n, i) => `<div class="seedrow"><span class="seed">${i + 1}</span><span>${teamLink(n)}</span><span class="faint small">${rec(T[n])}${i === 0 ? " · bye" : ""}</span></div>`).join("")}</div></div>`).join("");
  const post = d.post.length ? `<div class="section card"><h2>Postseason</h2><div class="tbl-wrap"><table><tbody>${d.post.map((g) => `<tr><td class="l faint">${esc(g.round)}</td><td class="l">${teamLink(g.away)}</td><td>${isNum(g.away_pts) ? `${g.away_pts}-${g.home_pts}` : "@"}</td><td class="l">${teamLink(g.home)}</td><td class="faint">${dateFmt(g.date)}</td></tr>`).join("")}</tbody></table></div></div>` : "";
  app.innerHTML = `
      <div class="page-head"><div class="title-row"><h1>${d.season} NFL Playoffs</h1>
        ${stamp([`${d.n_sims.toLocaleString()} simulations`], RATINGS.updated)}</div>${art("arc")}</div>
      <div class="controls">${seg("by", [["conf", "By conference"], ["div", "By division"]], by)}</div>
      ${post}
      <div class="section"><h3>If the season ended today</h3><div class="grid g2">${today}</div></div>
      ${tables}
      <details class="section fold"><summary>How the odds work</summary><div class="prose" style="max-width:none"><p>The rest of the regular season is played out with the game model. Each simulated season also nudges every team's strength by a random amount, sized by how unsure the ratings are. Division winners get the top four seeds in each conference, then come ${d.n_seeds - 4} wild cards. The higher seed hosts until the Super Bowl. ${d.official ? "Seeds are the official ones." : "Ties go to head-to-head, then division or conference record, then a coin flip."}</p></div></details>`;
  onSeg("by", (v) => { go(`${href("playoffs")}?by=${v}`); });
}

export { viewPlayoffs };
