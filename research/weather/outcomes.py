"""Scoring and results by weather and roof, against the site's own season-ahead backtest."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import common as exp
from hike2vec import model
from hike2vec.config import LEAGUE, ARTIFACTS
T = pd.read_pickle(f"{exp.OUT}/T2_{LEAGUE}.pkl")
d = T[T["margin"].notna() & (T["season"] >= 2009) & (T["season"] <= 2025)].copy()
W = ["out", "cold", "hot", "wind", "rain", "snow", "elev_k"]
tm = exp.TotX(W).fit(d)
c = tm.m.coef_[-len(W):]
print(LEAGUE, "games", len(d))
print("total points per unit:", dict(zip(W, np.round(c, 2))), "(cold/hot per 10F beyond 45/80, wind per 10 mph over 5)")
o = d[d["out"] > 0]
print("indoor share", round(1 - d["out"].mean(), 3), "| mean total indoor", round(d.loc[d.out == 0, "total"].mean(), 1), "outdoor", round(o["total"].mean(), 1))
# raw buckets with the totals model's expectation from team strength alone (no weather), in-sample
t0 = exp.TotX([]).fit(d)
d["exp_tot"] = t0.predict(d)
o = d[d["out"] > 0]
def show(name, m):
    x = d[m]
    print(f"  {name:28s} n {len(x):5d}  total {x['total'].mean():5.1f}  vs strength-only expectation {(x['total'] - x['exp_tot']).mean():+5.1f}"
          f"  home margin {x['margin'].mean():+5.1f}")
print("by condition (outdoor games unless noted):")
show("indoor", d["out"] == 0)
show("outdoor", d["out"] > 0)
for lo, hi in ((0, 10), (10, 15), (15, 20), (20, 99)):
    show(f"wind {lo}-{hi} mph", (d["out"] > 0) & d["wx_wind"].between(lo, hi - 1e-9))
for lo, hi in ((-50, 25), (25, 40), (40, 60), (60, 80), (80, 120)):
    show(f"temp {lo}-{hi} F", (d["out"] > 0) & d["wx_temp"].between(lo, hi - 1e-9))
show("rain", (d["out"] > 0) & (d["wx_rain"] > 0) & (d["wx_snow"] == 0))
show("snow", (d["out"] > 0) & (d["wx_snow"] > 0))
# home-field by roof, from the site's own backtest residuals
bt = pd.read_pickle(ARTIFACTS / "backtest.pkl").astype({"event_id": str})
x = bt.merge(T[["event_id", "out", "wx_temp", "wx_wind", "wx_rain", "wx_snow", "a_h_indoor", "b_h_indoor", "a_h_temp", "b_h_temp",
                "d_coldshock", "a_coldshock", "b_coldshock", "d_altgap", "elev", "b_h_elev", "a_team", "b_team"]].rename(columns={"a_team": "ta", "b_team": "tb"}), on="event_id")
x["res"] = x["margin"] - x["blend"]
x["line_res"] = x["margin"] + x["home_line"]
def res(name, m, sign=1):
    z = x[m]
    se = z["res"].std() / np.sqrt(max(len(z), 1))
    lr = (sign * z["line_res"]).mean() if z["home_line"].notna().any() else np.nan
    print(f"  {name:48s} n {len(z):4d}  vs site forecast {sign * z['res'].mean():+5.2f} (se {se:.2f})  vs closing line {lr:+5.2f}")
print("results beyond the site's season-ahead forecast (positive = better than forecast for the team named):")
cold = (x["out"] > 0) & (x["wx_temp"] < 35)
res("home team, outdoor games under 35F", cold)
res("home team, all games", x["out"] > -1)
res("dome visitor, outdoors under 35F (visitor's view)", cold & (x["b_h_indoor"] > 0.5), -1)
res("warm visitor (home normal 60F+), outdoors under 35F", cold & (x["b_h_indoor"] < 0.5) & (x["b_h_temp"] >= 60), -1)
res("cold-shocked visitor (20F+ colder than home normal)", (x["b_coldshock"] >= 2), -1)
res("dome visitor, any outdoor game", (x["out"] > 0) & (x["b_h_indoor"] > 0.5), -1)
res("visitor at 4,000+ ft (visitor from under 2,000 ft)", (x["elev"] >= 4000) & (x["b_h_elev"] < 2000), -1)
