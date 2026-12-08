"""How the DVOA-style rating relates to the site's other ratings: agreement, year-to-year stability, how well a
week-10 rating predicts the rest of the season, and the 2025 table.
usage: python research/dvoa/describe.py base.pkl dv.pkl"""
import os, sys, pickle
os.environ["HIKE2VEC_LEAGUE"] = "nfl"
import numpy as np
import pandas as pd

base = pickle.load(open(sys.argv[1], "rb"))
dv = pickle.load(open(sys.argv[2], "rb"))
G = base["G"]
f = base["finals"].merge(dv["finals"], on=["season", "team"], suffixes=("", "_x"))
lg = dv["lg_sv"]
for s in ("pts", "epa", "sr", "dv", "st"):
    f[s] = f[f"{s}_o"] - f[f"{s}_d"]
f = f[f["season"] <= 2025]
print("season-final net ratings, correlation across team-seasons 2008-2025")
print(f[["pts", "epa", "sr", "dv", "st"]].corr().round(2))
nxt = f.assign(season=f["season"] - 1)
y = f.merge(nxt, on=["season", "team"], suffixes=("", "_next"))
print("year to year r:", {s: round(np.corrcoef(y[s], y[s + "_next"])[0, 1], 2) for s in ("pts", "epa", "sr", "dv", "st")})
# week-10 rating vs the rest of the season's average point margin, and vs the rest of the season's points rating
sn = base["snaps"].merge(dv["snaps"], on=["season", "wk", "team"], suffixes=("", "_x"))
w = sn[(sn["wk"] == 10) & (sn["season"] <= 2025)].copy()
for s in ("pts", "epa", "sr", "dv", "st"):
    w[s] = w[f"{s}_o"] - w[f"{s}_d"]
tg = base["tg"]
rest = tg[(tg["wk"] >= 10) & (tg["stype"] == 2)].assign(m=lambda d: d["pts"] - d["opp_pts"]).groupby(["season", "team"])["m"].mean()
w = w.join(rest, on=["season", "team"])
print("week-10 rating vs rest-of-season average margin, r:", {s: round(np.corrcoef(w[s], w["m"])[0, 1], 3) for s in ("pts", "epa", "sr", "dv", "st")})
fit = np.linalg.lstsq(np.column_stack([w["pts"], w["dv"], np.ones(len(w))]), w["m"], rcond=None)[0]
print("rest-of-season margin ~ pts + dv:", fit.round(3))
# 2025 table, as percents of the league's average success value per play (defense: negative is better)
abbr = pd.concat([G[["home_id", "home_abbr"]].set_axis(["team", "abbr"], axis=1), G[["away_id", "away_abbr"]].set_axis(["team", "abbr"], axis=1)]).drop_duplicates("team", keep="last").set_index("team")["abbr"]
t = f[f["season"] == 2025].copy()
t["off"] = 100 * t["dv_o"] / lg[2025]
t["def"] = 100 * t["dv_d"] / lg[2025]
t["tot"] = t["off"] - t["def"]
t["abbr"] = t["team"].map(abbr)
t = t.sort_values("tot", ascending=False)
print(t[["abbr", "tot", "off", "def", "st", "epa", "pts"]].round(1).to_string(index=False))
