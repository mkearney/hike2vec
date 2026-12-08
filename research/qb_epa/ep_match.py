"""Match our 2026 dropbacks to nflverse's and compare expected points on the same plays.
usage: python research/qb_epa/ep_match.py base.pkl NFLVERSE_DIR   (base.pkl from research/dvoa/build.py)"""
import os
import pickle
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
os.environ["HIKE2VEC_LEAGUE"] = "nfl"
from hike2vec.epa import offense_plays  # noqa: E402

P = pickle.load(open(sys.argv[1], "rb"))["P"]
E = offense_plays(P[P.season == 2026])
E = E[E.kind == "pass"].copy()
E["last"] = E.passer.str.split(".").str[-1].str.replace(" Jr.", "", regex=False)
E["clk"], E["key"] = E.clock.round(), E.index
N = pd.read_parquet(f"{sys.argv[2]}/play_by_play_2026.parquet")
N = N[(N.season_type == "REG") & (N.qb_dropback == 1) & N.epa.notna()].copy()
N["last"] = N.name.str.split(".").str[-1].str.replace(" Jr.", "", regex=False)
N = N.assign(q=N.qtr, togo=N.ydstogo, clk_n=N.quarter_seconds_remaining, yl_n=N.yardline_100)
c = E.merge(N[["last", "q", "down", "togo", "yl_n", "clk_n", "epa", "ep", "game_id", "play_id"]],
            on=["last", "q", "down", "togo"], suffixes=("_o", "_n"))
c = c[(c.clk - c.clk_n).abs() <= 20]
c["dist"] = (c.clk - c.clk_n).abs() + (c.yl100 - c.yl_n).abs()
M = c.sort_values("dist").drop_duplicates("key").drop_duplicates(["game_id", "play_id"])
print(f"matched {len(M)} of {len(E)} dropbacks; EPA correlation {M.epa_o.corr(M.epa_n):.3f}; "
      f"slope of ours on theirs {np.polyfit(M.epa_n, M.epa_o, 1)[0]:.2f}")
M["ns"] = P.loc[M.key, "next_score"].to_numpy()
M["yb"] = (M.yl100 // 20) * 20
print("mean next score vs each model's EP, by yards to the goal line:")
print(M.groupby("yb")[["ns", "ep_o", "ep_n"]].mean().round(2).T.to_string())
print("slope of the actual next score on EP: ours %.2f, theirs %.2f" % (np.polyfit(M.ep_o, M.ns, 1)[0], np.polyfit(M.ep_n, M.ns, 1)[0]))
