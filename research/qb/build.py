"""Rebuild hike2vec's NFL inputs from the cached ESPN data (no network) and save them for the experiments."""
import os
import pickle
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # the repository
WORK = os.environ.get("WORK", "work")      # scratch inputs: base.pkl, nflverse/, pre/

os.environ["HIKE2VEC_LEAGUE"] = "nfl"
os.environ.setdefault("HIKE2VEC_TODAY", "2026-12-01")
sys.path.insert(0, ROOT)

import pandas as pd  # noqa: E402

from hike2vec import epa, parse, pipeline, qb, ratings  # noqa: E402
from hike2vec.config import FIRST_SEASON, current_season  # noqa: E402

OUT = sys.argv[1]
S_now = current_season()
seasons = range(FIRST_SEASON, S_now + 1)
events = pipeline.refresh(seasons, offline=True)
G, up = pipeline.load_games(events, seasons)
lines = pd.read_parquet(pipeline.LINES)
G = G.drop(columns=["home_line", "total_line", "line_provider"]).merge(lines, on="event_id", how="left")
P = parse.load("plays", seasons)
P = epa.prepare(P, G)
P = epa.add_epa(P, epa.load_model())
tg = ratings.team_games(G, P)
snaps, finals = ratings.snapshots(tg)
elo_pre, _ = ratings.elo(G)
kal_pre, _ = ratings.kalman(G)
qg = qb.qb_games(P, G)
priors = qb.draft_priors()
qbp, book, hist = qb.pregame(qg, G, priors)
keep = ["event_id", "season", "i", "off", "def", "kind", "passer_id", "rusher_id", "target_id", "epa", "success", "q", "clock",
        "hs", "as", "down", "togo", "yl100", "sack", "scramble", "interception", "fumble_lost", "td", "complete", "deep", "yds", "home_id"]
op = epa.offense_plays(P)[keep]
pickle.dump(dict(G=G, tg=tg, snaps=snaps, finals=finals, elo_pre=elo_pre, kal_pre=kal_pre, qg=qg, qbp=qbp,
                 priors=priors, op=op), open(OUT, "wb"))
print(len(G), "games", len(qbp), "team-games with a starter row")
