// The Matchup Lab: any two teams, anywhere.

import { $, esc, fmt, sgn, pct, art } from "./util.js";
import { app, CFB } from "./league.js";
import { logo, tcPair } from "./colors.js";
import { seg, onSeg, combo } from "./controls.js";
import { rec, TEAMS, RATINGS } from "./data.js";
import { MODEL, loadModel, predict } from "./model.js";

async function viewMatchup(_, params) {
  await loadModel();
  const names = Object.keys(TEAMS).sort();
  const top = RATINGS.teams;
  const st = { a: TEAMS[params.get("a")] ? params.get("a") : top[0].team, b: TEAMS[params.get("b")] ? params.get("b") : top[1].team, site: params.get("site") || "a", po: params.get("po") === "1" ? 1 : 0 };
  if (st.a === st.b) st.b = top.find((t) => t.team !== st.a).team;
  app.innerHTML = `
      <div class="page-head"><div><h1>Matchup Lab</h1><p class="sub">Any two teams${CFB ? " in Division I" : ""}, at either stadium or a neutral site. The live game model runs in your browser with each team's current ratings, expected starting quarterback, rest, and travel.</p></div>${art("neural")}</div>
      <div class="card"><div class="lab-pick"><div><label>Team A</label><div class="combo" id="ca"></div></div><div class="vs-mid">vs</div><div><label>Team B</label><div class="combo" id="cb"></div></div></div>
        <div class="controls" style="margin:14px 0 0">${seg("site", [["a", "A at home"], ["n", "Neutral"], ["b", "B at home"]], st.site)}${seg("po", [["0", "Regular season"], ["1", CFB ? "Postseason" : "Playoffs"]], String(st.po))}</div></div>
      <div id="mres"></div>`;
  const go = () => { history.replaceState(null, "", `#/matchup?a=${encodeURIComponent(st.a)}&b=${encodeURIComponent(st.b)}&site=${st.site}&po=${st.po}`); renderMatchup(st); };
  combo($("#ca"), names, st.a, (v) => { st.a = v; go(); });
  combo($("#cb"), names, st.b, (v) => { st.b = v; go(); });
  onSeg("site", (v) => { st.site = v; go(); });
  onSeg("po", (v) => { st.po = Number(v); go(); });
  renderMatchup(st);
}
function renderMatchup(st) {
  const r = predict(st.a, st.b, st.site, st.po);
  const last = (v) => v.p_pts_o - v.p_pts_d;
  const A = { ...TEAMS[st.a], last: last(r.A) }, B = { ...TEAMS[st.b], last: last(r.B) };
  const sa = (r.total + r.margin) / 2, sb = (r.total - r.margin) / 2;
  const maxAbs = Math.max(3, ...r.grp.map(([, v]) => Math.abs(v)));
  const bd = r.grp.map(([l, v]) => `<div class="bd-row"><span>${esc(l)}</span><div class="bd-bar"><span class="zero"></span><i style="${v >= 0 ? `left:50%;width:${(v / maxAbs) * 50}%;background:var(--ta, var(--accent))` : `right:50%;width:${(-v / maxAbs) * 50}%;background:var(--tb, var(--hot))`}"></i></div><span class="num">${sgn(v)}</span></div>`).join("");
  const duel = [["Power", "power", 1, false], ["Adj. points scored", "off", 1, false], ["Adj. points allowed", "def", 1, true], ["EPA/play, offense", "epa_o", 3, false], ["EPA/play, defense", "epa_d", 3, true],
    ["Pass EPA, offense", "pass_o", 3, false], ["Run EPA, offense", "rush_o", 3, false], ["QB value (EPA/db)", "qb_val", 3, false], ["Elo", "elo", 0, false], ["Dynamic rating", "kal", 1, false],
    ["Last season, adj. margin", "last", 1, false]].map(([l, k, d, inv]) => {
    const a = A[k], b = B[k], better = inv ? a < b : a > b;
    return `<div class="duel"><span class="${better ? "best" : ""}">${fmt(a, d)}</span><span class="small muted" style="text-align:center">${l}</span><span class="r ${!better && a !== b ? "best" : ""}">${fmt(b, d)}</span></div>`;
  }).join("");
  $("#mres").dataset.tc = tcPair(A, B, st.site === "a" ? "1" : st.site === "b" ? "2" : "");
  $("#mres").innerHTML = `
      <div class="section card"><div class="versus"><div class="side">${logo(A, "md")}<div><h2>${esc(A.name)}</h2><div class="small muted">${rec(A)} · QB ${esc(A.qb || "?")}</div></div></div>
        <div class="score"><b>${Math.round(sa)}</b><span class="faint">–</span><b>${Math.round(sb)}</b></div>
        <div class="side right"><div><h2>${esc(B.name)}</h2><div class="small muted">${rec(B)} · QB ${esc(B.qb || "?")}</div></div>${logo(B, "md")}</div></div>
        <div class="split" style="margin-top:16px"><div style="width:${Math.max(r.p * 100, 8)}%">${pct(r.p)}</div><div style="width:${Math.max((1 - r.p) * 100, 8)}%">${pct(1 - r.p)}</div></div>
        <p class="note" style="text-align:center">Predicted margin ${esc(A.team)} ${sgn(r.margin)} · total ${fmt(r.total)} · P(win) = Φ(margin / ${fmt(MODEL.sigma)})</p></div>
      <div class="section grid g2 top">
        <div class="card"><h2>Where the margin comes from</h2><p class="note" style="margin-top:-4px">The linear model's terms (scaled by its share of the blend) plus the network's share. Each bar takes the color of the team it helps. Team strength combines this season's and last season's ratings, Elo, and the dynamic rating. They overlap, so the model weighs them together.</p><div class="breakdown">${bd}</div></div>
        <div class="card"><h2>Side by side</h2>${duel}</div></div>`;
}

export { viewMatchup };
