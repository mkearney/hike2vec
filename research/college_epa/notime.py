# Research script. Inputs are the parquet files build_plays.py (college) and nfl_build.py (NFL) write to /tmp/bud.
"""Refit EP with down, distance and field position only (CFBD's PP inputs), recompute 2026 EPA, compare."""
import os, sys
os.environ["HIKE2VEC_LEAGUE"] = "cfb"
sys.path.insert(0, "/home/user/hike2vec"); sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np, pandas as pd
from hike2vec import epa, ratings
from sklearn.ensemble import HistGradientBoostingRegressor
from lib import garbage, play_ridge
P = pd.read_parquet("/tmp/bud/plays.parquet")
class NoTime:
    def __init__(s, m): s.m = m
    def predict(s, X):
        X = X.copy(); X[:, 3] = 900; X[:, 5] = 0; return s.m.predict(X)
m = P[P["kind"].isin(epa.SCRIM + ("special", "penalty")) & P["down"].between(1, 4) & P["yl100"].between(1, 99)
      & P["togo"].gt(0) & P["half"].lt(3) & P["off"].notna()]
X = epa._X(m["down"], m["togo"], m["yl100"], m["hsec"]); X[:, 3] = 900; X[:, 5] = 0
y = np.clip(m["next_score"].to_numpy(float), -7, 7)
hg = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.06, max_leaf_nodes=31, min_samples_leaf=300, random_state=0).fit(X, y)
cols = [c for c in P.columns if c not in ("ep", "epa", "success")]
P2 = epa.add_epa(P[cols], NoTime(hg))
P2[["event_id", "i", "ep", "epa", "success"]].to_parquet("/tmp/bud/epa_notime.parquet")
print("saved")
