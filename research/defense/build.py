"""Rebuild the live pipeline's model inputs from the cached ESPN data (no network) for one league and save them.
usage: HIKE2VEC_LEAGUE=nfl|cfb python build.py out.pkl"""
import os, sys, pickle
os.environ.setdefault("HIKE2VEC_TODAY", "2026-12-01")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # the repository
sys.path.insert(0, ROOT)
import pandas as pd
from hike2vec import epa, geo, parse, pipeline, qb, ratings
from hike2vec.config import COLLEGE, FIRST_SEASON, current_season

seasons = range(FIRST_SEASON, current_season() + 1)
events = pipeline.refresh(seasons, offline=True)
G, up = pipeline.load_games(events, seasons)
lines = pd.read_parquet(pipeline.LINES)
G = G.drop(columns=["home_line", "total_line", "line_provider"]).merge(lines, on="event_id", how="left")
prior = pipeline.level_prior(pipeline.MEMBERS) if COLLEGE else None
if COLLEGE:
    geo.set_college_homes(pd.concat([G, up], ignore_index=True))
P = parse.load("plays", seasons)
P = epa.prepare(P, G)
P = epa.add_epa(P, epa.load_model())
tg = ratings.team_games(G, P)
snaps, finals = ratings.snapshots(tg)
elo_pre, _ = ratings.elo(G, prior)
kal_pre, _ = ratings.kalman(G, prior=prior)
box = parse.load("players", seasons)
qg = qb.qb_games(P, G, box)
qbp, _, _ = qb.pregame(qg, G, qb.draft_priors())
pickle.dump(dict(G=G, tg=tg, snaps=snaps, finals=finals, elo_pre=elo_pre, kal_pre=kal_pre, qbp=qbp, box=box,
                 members={s: m for s, m in pipeline.MEMBERS.items()} if COLLEGE else None), open(sys.argv[1], "wb"))
print(len(G), "games;", len(box), "box rows")
