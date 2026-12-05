"""The linear game model and the totals model with weather and stadium inputs, season-ahead."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import common as exp
feats = exp
from hike2vec import model
from hike2vec.config import ARTIFACTS, LEAGUE
T, d = exp.load()
F = feats.make(T); Fc = feats.make(T, clim=True)
T = pd.concat([T, F], axis=1)
Tc = pd.concat([T.drop(columns=F.columns), Fc], axis=1)
T.to_pickle(f"{exp.OUT}/T2_{LEAGUE}.pkl"); Tc.to_pickle(f"{exp.OUT}/T2c_{LEAGUE}.pkl")
base, _ = exp.run(T)
old = pd.read_pickle(ARTIFACTS / "backtest.pkl")
m = base.merge(old[["event_id", "linear"]].astype({"event_id": str}), on="event_id")
print("games", len(base), "matched", len(m), "max |pred - committed linear|", float((m["pred"] - m["linear"]).abs().max()))
print("base ll", round(base["ll"].mean(), 4), "tot rmse", round(float(np.sqrt(((base.total - base.tpred) ** 2).mean())), 3))
W = ["out", "cold", "hot", "wind", "rain", "snow"]
variants = {
    "game weather (main effects)": (W + ["elev_k"], W + ["elev_k"]),
    "climate shock (cold, heat)": (["d_coldshock", "d_heatshock"], None),
    "dome team outdoors": (["d_domeout"], None),
    "dome team outdoors, bad weather": (["d_domeout_bad"], None),
    "altitude gap": (["d_altgap"], None),
    "surface mismatch": (["d_surf"], None),
    "wind x pass/run edge": (["wind_pass", "wind_rush"], None),
    "bad weather x pass/run edge": (["bad_pass", "bad_rush"], None),
    "bad weather x QB edge": (["bad_qb"], None),
    "bad weather x rating edge": (["bad_pts", "bad_elo"], None),
    "all familiarity": (["d_coldshock", "d_heatshock", "d_domeout", "d_altgap", "d_surf"], None),
    "totals: weather + wind x passing": (None, W + ["elev", "wind_passsum"]),
}
res = []
for k, (le, te) in variants.items():
    v, coefs = exp.run(T, le, te, totals=te is not None)
    r = exp.compare(base, v, k)
    if le:
        r["coef_last"] = np.round(coefs[-1], 3).tolist()
    res.append(r)
    print(r, flush=True)
# climatology-only versions of the weather pieces
for k, (le, te) in {"clim: game weather": (W + ["elev_k"], W + ["elev_k"]), "clim: climate shock": (["d_coldshock", "d_heatshock"], None)}.items():
    v, coefs = exp.run(Tc, le, te, totals=te is not None)
    r = exp.compare(base, v, k)
    print(r, flush=True)
