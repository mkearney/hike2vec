# Research script. Inputs are the parquet files build_plays.py (college) and nfl_build.py (NFL) write to /tmp/bud.
import os, sys
os.environ["HIKE2VEC_LEAGUE"] = "cfb"
sys.path.insert(0, "/home/user/hike2vec"); sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np, pandas as pd
from hike2vec import ratings, epa
from lib import garbage, play_ridge
G = pd.read_parquet("/tmp/bud/games.parquet"); P = pd.read_parquet("/tmp/bud/plays.parquet")
mem = pd.read_parquet("/tmp/bud/members.parquet")
NT = pd.read_parquet("/tmp/bud/epa_notime.parquet")
S = int(sys.argv[1]) if len(sys.argv) > 1 else 2026
g0 = G[G.season == S].copy(); g0["wk"] = ratings.week_index(g0)
p = P[P.event_id.isin(g0.event_id)]
pn = p.drop(columns=["ep", "epa", "success"]).merge(NT, on=["event_id", "i"], how="left")
fbs = set(mem[(mem.season == S) & (mem.level == "FBS")].team)
names = dict(zip(g0.home_id, g0.home_abbr)) | dict(zip(g0.away_id, g0.away_abbr))
rows = []
for epname, pp in (("ours", p), ("no clock", pn)):
    o_all = epa.offense_plays(pp); gt_all = garbage(o_all)
    for maxwk in (None, 14):
        g1 = g0 if maxwk is None else g0[g0.wk <= maxwk]
        for fb in (False, True):
            gg = g1[g1.home_id.isin(fbs) & g1.away_id.isin(fbs)] if fb else g1
            for gar in (False, True):
                oo = o_all[o_all.event_id.isin(gg.event_id) & (~gt_all if gar else True)]
                for meth in ("team-game", "play 175"):
                    if meth == "team-game":
                        tgx = ratings.team_games(gg, oo.assign(kneel=False, spike=False, no_play=False))
                        r = ratings.solve(tgx, sorted(set(tgx.team) | set(tgx.opp)))
                    else:
                        r = play_ridge(oo, gg)
                    r = r[r.team.isin(fbs)].set_index("team")
                    ro = r.epa_o.rank(ascending=False).astype(int); rd = r.epa_d.rank().astype(int)
                    rows.append(dict(ep=epname, weeks="all" if maxwk is None else f"<= {maxwk}", fbs_only=fb, no_garbage=gar, method=meth,
                                     ND_off=ro["87"], UGA_off=ro["61"], ND_def=rd["87"], UGA_def=rd["61"],
                                     top_off=",".join(names[t] for t in r.epa_o.sort_values(ascending=False).index[:3]),
                                     top_def=",".join(names[t] for t in r.epa_d.sort_values().index[:3])))
out = pd.DataFrame(rows); out.to_csv(f"/tmp/bud/grid_{S}.csv", index=False)
print(out.to_string(index=False))
