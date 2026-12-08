# Research script. Inputs are the parquet files build_plays.py (college) and nfl_build.py (NFL) write to /tmp/bud.
"""Rebuild college plays with EPA offline, for 2014-2026, and save to /tmp/bud."""
import os, sys, time
os.environ["HIKE2VEC_LEAGUE"] = "cfb"
sys.path.insert(0, "/home/user/hike2vec")
from hike2vec import pipeline, parse, epa, ratings
import pandas as pd
t = time.time()
first = int(sys.argv[1]) if len(sys.argv) > 1 else 2014
seasons = range(first, 2027)
events = pipeline.refresh(seasons, offline=True)
G, up = pipeline.load_games(events, seasons)
print("games", len(G), time.time() - t, flush=True)
P = parse.load("plays", seasons)
P = epa.prepare(P, G)
P = epa.add_epa(P, epa.load_model())
print("plays", len(P), time.time() - t, flush=True)
mem = pd.DataFrame([(s, k, v["level"], v.get("conf")) for s, m in pipeline.MEMBERS.items() for k, v in m.items()],
                   columns=["season", "team", "level", "conf"])
G.to_parquet("/tmp/bud/games.parquet"); mem.to_parquet("/tmp/bud/members.parquet")
P.to_parquet("/tmp/bud/plays.parquet")
print("done", time.time() - t)
