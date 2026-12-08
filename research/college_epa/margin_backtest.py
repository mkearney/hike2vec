# Research script. Inputs are the parquet files build_plays.py (college) and nfl_build.py (NFL) write to /tmp/bud.
"""Out-of-sample check: ratings from games before week w predict margins of week-w FBS vs FBS games."""
import os, sys
os.environ["HIKE2VEC_LEAGUE"] = "cfb"
sys.path.insert(0, "/home/user/hike2vec"); sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np, pandas as pd
from hike2vec import ratings, epa
from lib import garbage
G = pd.read_parquet("/tmp/bud/games.parquet"); P = pd.read_parquet("/tmp/bud/plays.parquet")
mem = pd.read_parquet("/tmp/bud/members.parquet")
NT = pd.read_parquet("/tmp/bud/epa_notime.parquet")
G["wk"] = ratings.week_index(G)
ratings.STATS = ["epa"]
O = {"ours": epa.offense_plays(P)}
pn = P.drop(columns=["ep", "epa", "success"]).merge(NT, on=["event_id", "i"], how="left")
O["noclock"] = epa.offense_plays(pn)
GT = {k: garbage(v).to_numpy() for k, v in O.items()}
fbs_of = {s: set(d.team) for s, d in mem[mem.level == "FBS"].groupby("season")}
G["fbsg"] = [h in fbs_of[s] and a in fbs_of[s] for h, a, s in zip(G.home_id, G.away_id, G.season)]

def solve_prior(tg, teams, prior, k):
    if prior is None or k == 0:
        return ratings.solve(tg, teams)
    po = tg.team.map(prior["epa_o"]).fillna(prior["epa_o"].mean()) ; pd_ = tg.opp.map(prior["epa_d"]).fillna(prior["epa_d"].mean())
    r = ratings.solve(tg.assign(epa=tg.epa - k * (po - po.mean() + pd_ - pd_.mean())), teams)
    r["epa_o"] += k * (r.team.map(prior["epa_o"]).fillna(prior["epa_o"].mean()) - prior["epa_o"].mean())
    r["epa_d"] += k * (r.team.map(prior["epa_d"]).fillna(prior["epa_d"].mean()) - prior["epa_d"].mean())
    return r

VAR = [("site (all D1, all plays)", "ours", False, False, 0), ("FBS only", "ours", True, False, 0),
       ("no garbage", "ours", False, True, 0), ("FBS only + no garbage", "ours", True, True, 0),
       ("FBS + no garbage + no-clock EP", "noclock", True, True, 0)] + \
      [(f"site + last-season prior k={k}", "ours", False, False, k) for k in (0.25, 0.5)] + \
      [(f"FBS + no garbage + prior k={k}", "ours", True, True, k) for k in (0.25, 0.5)]
rows = []
for name, ep, fb, gar, k in VAR:
    o = O[ep][~GT[ep]] if gar else O[ep]
    gg = G[G.fbsg] if fb else G
    TG = ratings.team_games(gg, o.assign(kneel=False, spike=False, no_play=False))
    finals = {}
    for s in range(2014, 2027):
        tg = TG[TG.season == s]
        teams = sorted(set(tg.team) | set(tg.opp))
        prior = finals.get(s - 1)
        if s >= 2015:
            for w in sorted(tg.wk.unique()):
                if w < 3: continue
                past = tg[tg.wk < w]
                r = solve_prior(past, teams, prior, k).set_index("team")
                cur = G[(G.season == s) & (G.wk == w) & G.fbsg & G.home_pts.notna()]
                for x in cur.itertuples():
                    if x.home_id not in r.index or x.away_id not in r.index: continue
                    h, a = r.loc[x.home_id], r.loc[x.away_id]
                    rows.append(dict(var=name, season=s, wk=w, home=0 if x.neutral else 1,
                                     d=(h.epa_o + a.epa_d) - (a.epa_o + h.epa_d), margin=x.home_pts - x.away_pts))
        finals[s] = ratings.solve(tg, teams).set_index("team")[["epa_o", "epa_d"]]
    print(name, "done", flush=True)
R = pd.DataFrame(rows); R.to_parquet("/tmp/bud/bt.parquet")
