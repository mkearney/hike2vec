# Research script. Inputs are the parquet files build_plays.py (college) and nfl_build.py (NFL) write to /tmp/bud.
"""Keep FCS games but let FCS teams shrink toward an FCS average (unpenalized level terms), not the FBS average."""
import os, sys
os.environ["HIKE2VEC_LEAGUE"] = "cfb"
sys.path.insert(0, "/home/user/hike2vec"); sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np, pandas as pd
from hike2vec import ratings, epa
G = pd.read_parquet("/tmp/bud/games.parquet"); P = pd.read_parquet("/tmp/bud/plays.parquet")
mem = pd.read_parquet("/tmp/bud/members.parquet")
G["wk"] = ratings.week_index(G)
fbs_of = {s: set(d.team) for s, d in mem[mem.level == "FBS"].groupby("season")}
G["fbsg"] = [h in fbs_of[s] and a in fbs_of[s] for h, a, s in zip(G.home_id, G.away_id, G.season)]

def ridge_lvl(d, teams, fcs, lam=2.5):
    d = d[d.epa.notna()]
    idx = {t: i for i, t in enumerate(teams)}; T, n = len(teams), len(d)
    X = np.zeros((n, 2 * T + 4)); r = np.arange(n)
    X[r, d.team.map(idx)] = 1; X[r, T + d.opp.map(idx)] = 1
    X[:, 2 * T] = d.home; X[:, 2 * T + 1] = 1
    X[:, 2 * T + 2] = d.team.isin(fcs); X[:, 2 * T + 3] = d.opp.isin(fcs)
    w = d.n.fillna(0).to_numpy(float); y = d.epa.to_numpy(float)
    A = X.T @ (X * w[:, None]); pen = np.full(2 * T + 4, lam * np.median(w)); pen[2 * T:] = 1e-6
    A[np.diag_indices_from(A)] += pen
    b = np.linalg.solve(A, X.T @ (w * y))
    lv_o, lv_d = b[2 * T + 2], b[2 * T + 3]
    return pd.DataFrame({"team": teams, "epa_o": b[:T] + np.where(np.isin(teams, list(fcs)), lv_o, 0),
                         "epa_d": b[T:2 * T] + np.where(np.isin(teams, list(fcs)), lv_d, 0)}).set_index("team")

TG = ratings.team_games(G, epa.offense_plays(P))
rows = []
for s in range(2015, 2027):
    tg = TG[TG.season == s]; teams = sorted(set(tg.team) | set(tg.opp)); fcs = set(teams) - fbs_of[s]
    for w in sorted(tg.wk.unique()):
        if w < 3: continue
        r = ridge_lvl(tg[tg.wk < w], teams, fcs)
        for x in G[(G.season == s) & (G.wk == w) & G.fbsg & G.home_pts.notna()].itertuples():
            h, a = r.loc[x.home_id], r.loc[x.away_id]
            rows.append(dict(var="all D1, FCS shrinks to FCS average", season=s, wk=w, home=0 if x.neutral else 1,
                             d=(h.epa_o + a.epa_d) - (a.epa_o + h.epa_d), margin=x.home_pts - x.away_pts))
R = pd.read_parquet("/tmp/bud/bt.parquet")
pd.concat([R, pd.DataFrame(rows)]).to_parquet("/tmp/bud/bt.parquet")
tg = TG[TG.season == 2026]; teams = sorted(set(tg.team) | set(tg.opp)); fcs = set(teams) - fbs_of[2026]
r = ridge_lvl(tg, teams, fcs); r = r[~r.index.isin(fcs)]
print("2026 final, FCS level: ND", int(r.epa_o.rank(ascending=False)["87"]), int(r.epa_d.rank()["87"]), "UGA", int(r.epa_o.rank(ascending=False)["61"]), int(r.epa_d.rank()["61"]))
