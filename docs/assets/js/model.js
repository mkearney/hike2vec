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
  const g = Math.min(Math.max((A.gp + B.gp) / 2 / MODEL.g_div, 0), 1), d = (k) => (A[k] || 0) - (B[k] || 0);
  const x = { d_elo: d("elo") / 25, d_elo_season: d("elo_season"), d_kal: d("kal"), d_play: d("play"),
    d_qb_val: d("qb_val"), d_qb_delta: d("qb_delta"), d_qb_new: d("qb_new"),
    d_rest: d("rest"), d_travel: d("travel"), home, "home*playoff": home * playoff, d_talent: d("talent") / 100,
    "d_talent/wk": d("talent") / 100 / Math.max(wk, 1), d_roster: d("roster"),
    d_exp: A.exp == null || B.exp == null ? 0 : d("exp") };   // experience counts once both teams have played
  for (const p of ["", "p_"]) for (const s of ["pts", "epa"]) {
    const n = `d_${p}${s}_net`; x[n] = d(p + s + "_o") - d(p + s + "_d"); x["g*" + n] = g * x[n];
  }
  return MODEL.lin.names.map((n) => x[n] ?? 0);
}
// the expected total's inputs by name (Total._X in model.py). The first four are from the model before it had the
// scoring and pace ratings, whose model.json lists no names.
function totX(A, B) {
  const g = Math.min(Math.max((A.gp + B.gp) / 2 / MODEL.g_div, 0), 1), both = (k) => (A[k] || 0) + (B[k] || 0);
  const cur = both("pts_o") + both("pts_d"), pri = both("p_pts_o") + both("p_pts_d");
  const x = { cur, pri, "g*cur": g * cur, "g*pri": g * pri, epa: both("epa_o") + both("epa_d"), lg_total: MODEL.lg_total, qbs: both("qb_val"),
    scoring: both("scoring"), pace: both("pace"), mismatch: Math.abs(A.kal - B.kal) };
  return (MODEL.total.names || ["cur", "pri", "g*cur", "g*pri", "epa", "lg_total", "qbs"]).map((n) => x[n]);
}
function predict(a, b, site, playoff) {
  const A = { ...VEC.teams[a] }, B = { ...VEC.teams[b] };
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
  const tx = totX(A, B), total = MODEL.total.coef.reduce((s, c, i) => s + c * tx[i], MODEL.total.b);
  const names = MODEL.lin.names, contrib = lx.map((v, i) => v * MODEL.lin.coef[i]);
  // these ratings overlap, so the model's weights on them only make sense together: one of them can pull against the
  // team it rates higher. One bar for all of them.
  const strength = names.filter((n) => n.endsWith("_net") || ["d_elo", "d_elo_season", "d_kal", "d_play"].includes(n));
  const grp = [["Team strength", strength], ["Quarterbacks", ["d_qb_val", "d_qb_delta", "d_qb_new"]], ["Rest and travel", ["d_rest", "d_travel"]],
    ["Home field", ["home", "home*playoff"]], ["Recruiting talent", ["d_talent", "d_talent/wk"]], ["Experience", ["d_exp"]], ["Roster value", ["d_roster"]]]
    .map(([l, ns]) => [l, ns.map((n) => names.indexOf(n)).filter((i) => i >= 0)]).filter(([, ix]) => ix.length)
    .map(([l, ix]) => [l, (1 - MODEL.w_net) * ix.reduce((s, i) => s + contrib[i], 0)]);
  if (MODEL.w_net) grp.push(["Matchup network", MODEL.w_net * net]);   // no bar while the network has no weight
  return { margin, p: Phi(margin / MODEL.sigma), total, grp, A, B };
}

export { MODEL, loadModel, resetModel, predict };
