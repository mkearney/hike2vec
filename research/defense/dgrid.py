"""Tackle and hit weights for the defender rating, scored by how well last season's values predict this season's
team defense. usage: python dgrid.py plays.pkl credits.parquet base.pkl (credits are built if the file is missing)"""
import os
import sys, pickle, io, contextlib
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # the repository
sys.path.insert(0, ROOT)
import numpy as np, pandas as pd
from hike2vec import defenders
D = pickle.load(open(sys.argv[1], "rb"))
P, box = D["P"], D["box"]
box["athlete_id"] = box["athlete_id"].astype(str); box["team_id"] = box["team_id"].astype(str)
B = pickle.load(open(sys.argv[3], "rb"))
if os.path.exists(sys.argv[2]):
    C = pd.read_parquet(sys.argv[2])
else:                                   # the play-level credits, saved for the next run
    C = defenders.credits(P[P["season"] >= defenders.FIRST_SEASON], box, offense=B["finals"])
    C.to_parquet(sys.argv[2])
F = B["finals"][["season", "team", "epa_d", "pts_d"]].copy(); F["team"] = F["team"].astype(str)
pdv = defenders.pd_value(P)
K = 6.0


def score(V, col="pts"):
    Pq = V.groupby(["season", "athlete_id"])[[col, "g"]].sum()
    rate = Pq[col] / Pq["g"]
    lo = float(rate[Pq["g"] >= 8].quantile(0.25))
    prev = Pq.reset_index().assign(season=lambda x: x["season"] + 1).set_index(["season", "athlete_id"])
    r_prev = (prev[col] + K * lo) / (prev["g"] + K)
    cur = V[["season", "team_id", "athlete_id", "g"]].copy()
    cur["share"] = cur["g"] / cur.groupby(["season", "team_id"])["g"].transform("max")
    cur = cur[cur["season"] >= 2010]
    cur["v"] = r_prev.reindex(list(zip(cur["season"], cur["athlete_id"]))).fillna(lo).to_numpy()
    T = (cur["v"] * cur["share"]).groupby([cur["season"], cur["team_id"]]).sum().rename("m").reset_index().rename(columns={"team_id": "team"})
    T = T.merge(F, on=["season", "team"]).merge(F.assign(season=F["season"] + 1).rename(columns={"epa_d": "p_epa_d", "pts_d": "p_pts_d"}), on=["season", "team"])
    T = T[T["season"] <= 2025]
    out = []
    for y in ("epa_d", "pts_d"):
        base = np.column_stack([np.ones(len(T)), T["p_" + y]])
        ss = ((T[y] - base @ np.linalg.lstsq(base, T[y], rcond=None)[0]) ** 2).sum()
        X = np.column_stack([base, T["m"]])
        s1 = ((T[y] - X @ np.linalg.lstsq(X, T[y], rcond=None)[0]) ** 2).sum()
        out.append((ss - s1) / ((T[y] - T[y].mean()) ** 2).sum())
    return out


def stab(V, col="pts"):
    a = V[V.g >= 10].groupby(["season", "athlete_id"])[[col, "g"]].sum()
    a["r"] = a[col] / a["g"]
    b = a.reset_index(); b["season"] -= 1
    j = a.reset_index().merge(b, on=["season", "athlete_id"])
    return np.corrcoef(j["r_x"], j["r_y"])[0, 1]


for tk in (1.0, 0.5, 0.3, 0.2, 0.1, 0.0):
    for hit in (0.5, 1.0):
        defenders.TACKLE = tk
        defenders.WEIGHT.update({"hit": hit})
        V = defenders.season_values(C, box, pdv)
        e, p = score(V)
        print(f"tackle x{tk:4} hit {hit:3}: gain epa_d {e:+.3f} pts_d {p:+.3f} mean {(e + p) / 2:+.4f}  y2y r {stab(V):.2f}", flush=True)
