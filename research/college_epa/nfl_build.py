# Research script. Inputs are the parquet files build_plays.py (college) and nfl_build.py (NFL) write to /tmp/bud.
import os, sys
os.environ["HIKE2VEC_LEAGUE"] = "nfl"; os.environ.setdefault("HIKE2VEC_TODAY", "2026-12-08")
sys.path.insert(0, "/home/user/hike2vec")
from hike2vec import pipeline, parse, epa
seasons = range(2008, 2027)
events = pipeline.refresh(seasons, offline=True)
G, up = pipeline.load_games(events, seasons)
P = epa.add_epa(epa.prepare(parse.load("plays", seasons), G), epa.load_model())
G.to_parquet("/tmp/bud/nfl_games.parquet"); P.to_parquet("/tmp/bud/nfl_plays.parquet"); print(len(G), len(P))
