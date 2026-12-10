// The game model, run in the browser: a linear model and a small neural net on the two teams' vectors.

import { Phi } from "./util.js";
import { get } from "./data.js";

// ================================================================ MATCHUPS (the game model in the browser)
let MODEL = null, VEC = null;
async function loadModel() { [MODEL, VEC] = await Promise.all([get("model.json"), get("vectors.json")]); }
const resetModel = () => { MODEL = null; VEC = null; };
const relu = (v) => v.map((x) => (x > 0 ? x : 0));
function mlp(net, x) {
  let h = x;
  for (let l = 0; l < net.W.length; l++) {
    const W = net.W[l], b = net.b[l], out = new Array(b.length);
    for (let j = 0; j < b.length; j++) { let s = b[j]; for (let i = 0; i < h.length; i++) s += h[i] * W[i][j]; out[j] = s; }
    h = l < net.W.length - 1 ? relu(out) : out;
  }
  return h[0];
}
const miles = (a, b) => {
  if (!a || !b) return 0;
  const r = Math.PI / 180, la1 = a[0] * r, la2 = b[0] * r, dl = (b[1] - a[1]) * r, dp = la2 - la1;
  const h = Math.sin(dp / 2) ** 2 + Math.cos(la1) * Math.cos(la2) * Math.sin(dl / 2) ** 2;
  return 3958.8 * 2 * Math.asin(Math.sqrt(h));
};
// one input per name in MODEL.lin.names (Linear.names in model.py); made-up games get zero weather and no seed lock
function linX(A, B, home, playoff, wk) {
  const g = Math.min(Math.max((A.gp + B.gp) / 2 / MODEL.g_div, 0), 1), d = (k) => (A[k] || 0) - (B[k] || 0), x = [];
  for (const p of ["", "p_"]) for (const s of ["pts", "epa"]) { const v = d(p + s + "_o") - d(p + s + "_d"); x.push(v, g * v); }
  x.push(d("elo") / 25, d("kal"), d("qb_val"), d("qb_delta"), d("rest"), d("travel"), home, home * playoff);
  const extra = { d_talent: d("talent") / 100, "d_talent/wk": d("talent") / 100 / Math.max(wk, 1), d_roster: d("roster") };
  for (const n of MODEL.lin.names.slice(x.length)) x.push(extra[n] ?? 0);
  return x;
}
// over: team -> vector, in place of the published one (the Trades page's teams after a trade)
function predict(a, b, site, playoff, over = null) {
  const A = { ...((over && over[a]) || VEC.teams[a]) }, B = { ...((over && over[b]) || VEC.teams[b]) };
  const home = site === "a" ? 1 : site === "b" ? -1 : 0;
  const dist = miles(VEC.loc[a], VEC.loc[b]) / 1000;
  A.travel = site === "b" ? dist : 0; B.travel = site === "a" ? dist : 0;
  const wk = playoff ? (site === "n" ? MODEL.sb_wk : MODEL.post_wk) : MODEL.wk_now;
  const lx = linX(A, B, home, playoff, wk);
  const lin = lx.reduce((s, v, i) => s + v * MODEL.lin.coef[i], 0);
  const nx = (P, Q, h) => [...MODEL.net_feats.map((k) => P[k]), ...MODEL.net_feats.map((k) => Q[k]), h, playoff, wk / 22];
  const f = (x) => { const z = x.map((v, i) => (v - MODEL.net.mu[i]) / MODEL.net.sd[i]); return MODEL.net.nets.reduce((s, n) => s + mlp(n, z), 0) / MODEL.net.nets.length; };
  const net = (f(nx(A, B, home)) - f(nx(B, A, -home))) / 2;
  const margin = MODEL.w_net * net + (1 - MODEL.w_net) * lin;
  const g = Math.min(Math.max((A.gp + B.gp) / 2 / MODEL.g_div, 0), 1);
  const cur = A.pts_o + B.pts_d + B.pts_o + A.pts_d, pri = A.p_pts_o + B.p_pts_d + B.p_pts_o + A.p_pts_d, ep = A.epa_o + B.epa_d + B.epa_o + A.epa_d;
  const tx = [cur, pri, g * cur, g * pri, ep, MODEL.lg_total];
  const total = tx.reduce((s, v, i) => s + v * MODEL.total.coef[i], MODEL.total.b);
  const contrib = lx.map((v, i) => v * MODEL.lin.coef[i]);
  const at = (n) => MODEL.lin.names.indexOf(n);
  // this season's and last season's ratings, Elo, and the dynamic rating overlap, so the model's weights on them only
  // make sense together: one of them can pull against the team it rates higher. One bar for all four.
  const grp = [["Team strength", [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]], ["Quarterbacks", [10, 11]], ["Rest and travel", [12, 13]], ["Home field", [14, 15]],
    ["Recruiting talent", [at("d_talent"), at("d_talent/wk")]], ["Roster value", [at("d_roster")]]]
    .map(([l, ix]) => [l, ix.filter((i) => i >= 0)]).filter(([, ix]) => ix.length)
    .map(([l, ix]) => [l, (1 - MODEL.w_net) * ix.reduce((s, i) => s + contrib[i], 0)]);
  grp.push(["Matchup network", MODEL.w_net * net]);
  return { margin, p: Phi(margin / MODEL.sigma), total, grp, A, B };
}

const teamVec = (t) => ({ ...VEC.teams[t] });

export { MODEL, loadModel, resetModel, predict, teamVec };
