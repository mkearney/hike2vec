"""Save plays with EPA and text, plus box scores, for one league (defender work)."""
import os, sys, pickle
os.environ.setdefault("HIKE2VEC_TODAY", "2026-12-01")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # the repository
sys.path.insert(0, ROOT)
import pandas as pd
from hike2vec import epa, parse, pipeline
from hike2vec.config import FIRST_SEASON, current_season
seasons = range(FIRST_SEASON, current_season() + 1)
events = pipeline.refresh(seasons, offline=True)
G, up = pipeline.load_games(events, seasons)
P = parse.load("plays", seasons)
P = epa.prepare(P, G)
P = epa.add_epa(P, epa.load_model())
box = parse.load("players", seasons)
pickle.dump(dict(P=P, box=box, G=G), open(sys.argv[1], "wb"))
print(len(P), "plays")
