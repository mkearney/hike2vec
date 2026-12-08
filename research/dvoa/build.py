"""Rebuild the NFL pipeline's modelling table and the play table with EPA from the cached data (no network).
usage: python research/dvoa/build.py out.pkl"""
import os, sys, pickle
os.environ.setdefault("HIKE2VEC_TODAY", "2026-12-08")
os.environ["HIKE2VEC_LEAGUE"] = "nfl"
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
import pandas as pd
from hike2vec import epa, features, parse, pipeline, playoffs, qb, ratings, roster, weather
from hike2vec.config import FIRST_SEASON, current_season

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
qg = qb.qb_games(P, G, parse.load("players", seasons))
qbp, _, _ = qb.pregame(qg, G, qb.draft_priors())
ros = roster.event_values(G, seasons)
locks = playoffs.final_week_locks(G)
G2 = G.copy()
sides = features.side_frame(G2, snaps, finals, elo_pre, kal_pre, qbp, None, ros, locks)
T = features.game_table(G2, sides)
T = weather.attach(T, weather.game_weather(G2, events, offline=True))
lgt = G.assign(t=G["home_pts"] + G["away_pts"]).groupby("season")["t"].mean()
T["lg_total"] = T["season"].map(lambda s: lgt.get(s - 1, lgt.get(s, 44.0)))
pickle.dump(dict(G=G, P=P, tg=tg, snaps=snaps, finals=finals, T=T), open(sys.argv[1], "wb"))
print(len(G), "games;", len(P), "plays;", len(T), "table rows")
