# Research script. Inputs are the parquet files build_plays.py (college) and nfl_build.py (NFL) write to /tmp/bud.
"""Down-weight garbage-time plays instead of dropping them; margin backtest like backtest.py."""
import os, sys
os.environ["HIKE2VEC_LEAGUE"] = "cfb"
sys.path.insert(0, "/home/user/hike2vec"); sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np, pandas as pd
from hike2vec import ratings, epa
from lib import garbage
G = pd.read_parquet("/tmp/bud/games.parquet"); P = pd.read_parquet("/tmp/bud/plays.parquet")
mem = pd.read_parquet("/tmp/bud/members.parquet")
G["wk"] = ratings.week_index(G); ratings.STATS = ["epa"]
fbs_of = {s: set(d.team) for s, d in mem[mem.level == "FBS"].groupby("season")}
G["fbsg"] = [h in fbs_of[s] and a in fbs_of[s] for h, a, s in zip(G.home_id, G.away_id, G.season)]
o = epa.offense_plays(P).copy()
gt = garbage(o).to_numpy()
ev = o["event_id"]
hs = o.groupby(ev)["hs_c"].shift().fillna(0); as_ = o.groupby(ev)["as_c"].shift().fillna(0)
m = (hs - as_).abs().to_numpy(); q = o["q"].fillna(1).to_numpy()
base_tg = ratings.team_games(G, o)
def tg_weighted(w):
    x = o.assign(w=w, we=w * o.epa)
    a = x.groupby(["event_id", "off"]).agg(sw=("w", "sum"), swe=("we", "sum")).reset_index().rename(columns={"off": "team"})
    a["epa_w"] = a.swe / a.sw.where(a.sw > 0)
    t = base_tg.merge(a[["event_id", "team", "sw", "epa_w"]], on=["event_id", "team"], how="left")
    return t.assign(epa=t.epa_w, n=t.sw)
VAR = {f"garbage weight {g}": np.where(gt, g, 1.0) for g in (1.0, 0.5, 0.25, 0.0)}
# smooth: second half only, weight falls off past a 17-point lead (half by 31 points)
VAR["smooth, 2nd half, past 17 pts"] = np.where(q >= 3, np.exp(-np.log(2) * np.maximum(0, m - 17) / 14), 1.0)
rows = []
for name, w in VAR.items():
    TG = tg_weighted(w)
    for s in range(2015, 2027):
        tg = TG[TG.season == s]; teams = sorted(set(tg.team) | set(tg.opp))
        for wk in sorted(tg.wk.unique()):
            if wk < 3: continue
            r = ratings.solve(tg[tg.wk < wk], teams).set_index("team")
            for x in G[(G.season == s) & (G.wk == wk) & G.fbsg & G.home_pts.notna()].itertuples():
                h, a = r.loc[x.home_id], r.loc[x.away_id]
                rows.append(dict(var=name, season=s, wk=wk, home=0 if x.neutral else 1,
                                 d=(h.epa_o + a.epa_d) - (a.epa_o + h.epa_d), margin=x.home_pts - x.away_pts))
    tg = TG[TG.season == 2026]; r = ratings.solve(tg, sorted(set(tg.team) | set(tg.opp)))
    r = r[r.team.isin(fbs_of[2026])].set_index("team")
    print(name, "| 2026 ND off/def", int(r.epa_o.rank(ascending=False)["87"]), int(r.epa_d.rank()["87"]),
          "UGA", int(r.epa_o.rank(ascending=False)["61"]), int(r.epa_d.rank()["61"]), "TEX def", int(r.epa_d.rank()["251"]), flush=True)
pd.DataFrame(rows).to_parquet("/tmp/bud/bt.parquet")
