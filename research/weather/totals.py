"""Totals with forecast-like inputs at test time: train on observed weather, predict from observed plus forecast-sized
errors (temperature sd 3F, wind sd 3.5 mph, rain and snow pulled a third of the way to the venue's normal chance)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as exp  # noqa: E402,F401
import pickle
import numpy as np, pandas as pd
from hike2vec import weather, model, geo
from hike2vec.config import LEAGUE, COLLEGE, FIRST_TEST_SEASON, FIRST_TRAIN_SEASON
d = pickle.load(open(f"{exp.OUT}/T_{LEAGUE}.pkl", "rb"))
G = d["G"]
if COLLEGE:
    geo.set_college_homes(G)
gw = weather.game_weather(G, d["events"], offline=True)
v = weather.venue_info(G, d["events"]); v["lon"] = [x[1] if x else np.nan for x in v["loc"]]
nrm = pd.read_parquet(weather.NORMALS)
nn = weather.lookup_normals(nrm, v["station"], v["date"], v["season"], v["lon"].fillna(-90)); nn.index = v.index
nn["event_id"] = v["event_id"].astype(str).to_numpy()
nn = nn.set_index("event_id")
rng = np.random.default_rng(0)
fc = gw.copy()
fc["temp"] = fc["temp"] + rng.normal(0, 3, len(fc))
fc["wind"] = np.clip(fc["wind"] + rng.normal(0, 3.5, len(fc)), 0, None)
for c in ("rain", "snow"):
    fc[c] = (2 / 3) * fc[c].astype(float) + (1 / 3) * fc["event_id"].map(nn[c]).fillna(weather.DEFAULT[c]).to_numpy()
clim = gw.copy()
for c in ("temp", "wind", "rain", "snow"):
    clim[c] = clim["event_id"].map(nn[c]).to_numpy()
T = weather.attach(d["T"], gw)
Tf = weather.attach(d["T"], fc)
Tc = weather.attach(d["T"], clim)
T0 = T.drop(columns=weather.WX)
res = {k: [] for k in ("none", "observed", "forecast-like", "normals")}
for S in range(FIRST_TEST_SEASON, 2026):
    tr = T[(T.season >= FIRST_TRAIN_SEASON) & (T.season < S) & T.margin.notna()]
    m1 = model.Total().fit(tr)
    m0 = model.Total().fit(tr.drop(columns=weather.WX))
    for k, X, m in (("none", T0, m0), ("observed", T, m1), ("forecast-like", Tf, m1), ("normals", Tc, m1)):
        te = X[(X.season == S) & X.margin.notna()]
        res[k].append(te["total"] - m.predict(te))
e0 = pd.concat(res["none"])
for k, e in res.items():
    e = pd.concat(e)
    dm = (e ** 2 - e0 ** 2).to_numpy()
    lo, hi = model._boot_ci(dm)
    print(f"{LEAGUE} {k:14s} totals RMSE {np.sqrt((e ** 2).mean()):.3f}  MSE change {dm.mean():+.2f} ({lo:+.2f} to {hi:+.2f})")
