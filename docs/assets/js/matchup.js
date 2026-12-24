// The Matchups page: any two teams, anywhere.

import { $, esc, fmt, pct, ord, art } from "./util.js";
import { app, CFB, href } from "./league.js";
import { logo, tcPair } from "./colors.js";
import { seg, onSeg, combo } from "./controls.js";
import { rec, TEAMS, RATINGS } from "./data.js";
import { loadModel, predict } from "./model.js";
import { field } from "./field.js";

async function viewMatchup(_, params) {
  await loadModel();
  const names = Object.keys(TEAMS).sort();
  const top = RATINGS.teams;
  const st = { a: TEAMS[params.get("a")] ? params.get("a") : top[0].team, b: TEAMS[params.get("b")] ? params.get("b") : top[1].team, site: params.get("site") || "a", po: params.get("po") === "1" ? 1 : 0 };
  if (st.a === st.b) st.b = top.find((t) => t.team !== st.a).team;
  app.innerHTML = `
      <div class="page-head"><div><h1>Matchups</h1></div>${art("neural")}</div>
      <div class="card"><div class="lab-pick"><div><label>Team A</label><div class="combo" id="ca"></div></div><div class="vs-mid">vs</div><div><label>Team B</label><div class="combo" id="cb"></div></div></div>
        <div class="controls" style="margin:14px 0 0">${seg("site", [["a", "A at home"], ["n", "Neutral"], ["b", "B at home"]], st.site)}${seg("po", [["0", "Regular season"], ["1", CFB ? "Postseason" : "Playoffs"]], String(st.po))}</div></div>
      <div id="mres"></div>`;
  const go = () => { history.replaceState(null, "", `${href("matchup")}?a=${encodeURIComponent(st.a)}&b=${encodeURIComponent(st.b)}&site=${st.site}&po=${st.po}`); renderMatchup(st); };
  combo($("#ca"), names, st.a, (v) => { st.a = v; go(); });
  combo($("#cb"), names, st.b, (v) => { st.b = v; go(); });
  onSeg("site", (v) => { st.site = v; go(); });
  onSeg("po", (v) => { st.po = Number(v); go(); });
  renderMatchup(st);
}
function renderMatchup(st) {
  const r = predict(st.a, st.b, st.site, st.po);
  const A = TEAMS[st.a], B = TEAMS[st.b];
  const sa = (r.total + r.margin) / 2, sb = (r.total - r.margin) / 2;
  $("#mres").dataset.tc = tcPair(A, B, st.site === "a" ? "1" : st.site === "b" ? "2" : "");
  $("#mres").innerHTML = `
      <div class="section card"><div class="versus"><div class="side">${logo(A, "md")}<div><h2>${esc(A.name)}</h2><div class="small muted">${rec(A)} · QB ${esc(A.qb || "?")}</div></div></div>
        <div class="score" title="${esc(r.margin >= 0 ? A.team : B.team)} by ${fmt(Math.abs(r.margin))}, total ${fmt(r.total)}"><b>${Math.round(sa)}</b><span class="faint">–</span><b>${Math.round(sb)}</b></div>
        <div class="side right"><div><h2>${esc(B.name)}</h2><div class="small muted">${rec(B)} · QB ${esc(B.qb || "?")}</div></div>${logo(B, "md")}</div></div>
        <div class="split" style="margin-top:16px"><div style="width:${Math.max(r.p * 100, 8)}%">${pct(r.p)}</div><div style="width:${Math.max((1 - r.p) * 100, 8)}%">${pct(1 - r.p)}</div></div></div>
      ${fieldCard(A, B, r)}`;
}

// ---------------------------------------------------------------- edges, goal line to goal line
// Each row is a strip of field with a goalpost at each end. The football sits nearer the team the row favors.
// Numbers stay in the hover text.
function strip(lab, f, tip) {
  const side = f > 0.04 ? "a" : f < -0.04 ? "b" : "";
  return `<div class="fd-row" title="${esc(tip)}"><span class="fd-lab">${esc(lab)}</span>${field(60, 60 - f * 46, side)}</div>`;
}
// offense against defense on one stat; both ends of the field count. hi: higher is better for the offense
const FIELD = [["Scoring", "off", "def"], ["Passing", "pass_o", "pass_d"], ["Running", "rush_o", "rush_d"], ["Play success", "sr_o", "sr_d"]];
const FIELD_TIP = { "Play success": "Share of plays that gain enough yards to stay on schedule" };
function fieldCard(A, B, r) {
  const all = RATINGS.teams, n = all.length;
  const rank = (k, v, s) => 1 + all.filter((t) => typeof t[k] === "number" && s * (t[k] - v) > 0).length;
  const clamp = (v) => Math.max(-1, Math.min(1, v));
  const pts = (v) => (Math.abs(v) < 0.05 ? "No edge" : `${v > 0 ? A.team : B.team} +${fmt(Math.abs(v))} points`);
  const TIPS = { "Team strength": CFB ? "The dynamic rating, play grade, this season's Elo, and last season's EPA" : "The dynamic rating, play grade, and Elo",
    ...(CFB && { Quarterbacks: "How good each starter is, and how unproven" }),
    Experience: "Past seasons' yards from players who have played this season", "Matchup network": "How the neural network's read of these two teams moves the line" };
  const forecast = r.grp.map(([l, v]) => strip(l === "Matchup network" ? "Matchup model" : l, Math.abs(v) < 0.3 ? 0 : clamp(v / 8), `${TIPS[l] ? TIPS[l] + ". " : ""}${pts(v)}.`)).join("");
  // z-scores, not percentiles, so two top teams still pull apart. Defense stats: lower is better
  const Z = (k, v) => { const xs = all.map((t) => t[k]).filter((x) => typeof x === "number"), m = xs.reduce((a, x) => a + x, 0) / xs.length;
    const sd = Math.sqrt(xs.reduce((a, x) => a + (x - m) ** 2, 0) / xs.length) || 1; return (v - m) / sd; };
  const edge = (o, d, ko, kd) => Z(ko, o[ko]) + Z(kd, d[kd]);   // offense quality plus how much the defense gives up
  const floor = FIELD.map(([l, ko, kd]) => {
    const fav = (edge(A, B, ko, kd) - edge(B, A, ko, kd)) / 2 / 1.5;
    const tip = `${FIELD_TIP[l] ? FIELD_TIP[l] + ". " : ""}${A.team} offense ${ord(rank(ko, A[ko], 1))}, ${B.team} defense ${ord(rank(kd, B[kd], -1))}. ${B.team} offense ${ord(rank(ko, B[ko], 1))}, ${A.team} defense ${ord(rank(kd, A[kd], -1))}. Ranks of ${n}.`;
    return strip(l, Math.abs(fav) < 0.06 ? 0 : clamp(fav), tip);
  }).join("");
  return `<div class="section card fd-card"><div class="fd">
    <div class="fd-head"><span class="fd-lab"></span><div class="fd-names"><span class="a">${logo(A, "sm")}${esc(A.team)}</span><span class="b">${esc(B.team)}${logo(B, "sm")}</span></div></div>
    <h3 class="fd-grp">Forecast</h3>${forecast}<h3 class="fd-grp">On the field</h3>${floor}</div></div>`;
}

export { viewMatchup };
