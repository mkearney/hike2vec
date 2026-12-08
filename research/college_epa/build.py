"""Rebuild the college modelling table from cached data (no network) and run the season-ahead backtest, with or
without the FCS level term in the adjusted ratings.
usage: python research/college_epa/build.py out.pkl [--no-fcs]"""
import os, sys, pickle
os.environ.setdefault("HIKE2VEC_TODAY", "2026-12-08")
os.environ["HIKE2VEC_LEAGUE"] = "cfb"
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
import pandas as pd
from hike2vec import epa, features, model, parse, pipeline, qb, ratings, talent, weather
from hike2vec.config import FIRST_SEASON, current_season

S_now = current_season()
seasons = range(FIRST_SEASON, S_now + 1)
events = pipeline.refresh(seasons, offline=True)
G, up = pipeline.load_games(events, seasons)
lines = pd.read_parquet(pipeline.LINES)
G = G.drop(columns=["home_line", "total_line", "line_provider"]).merge(lines, on="event_id", how="left")
prior = pipeline.level_prior(pipeline.MEMBERS)
from hike2vec import geo
geo.set_college_homes(pd.concat([G, up], ignore_index=True))
P = parse.load("plays", seasons)
P = epa.prepare(P, G)
P = epa.add_epa(P, epa.load_model())
fcs = None if "--no-fcs" in sys.argv else {(s, t) for s, m in pipeline.MEMBERS.items() for t, v in m.items() if v["level"] != "FBS"}
tg = ratings.team_games(G, P, fcs)
snaps, finals = ratings.snapshots(tg)
elo_pre, _ = ratings.elo(G, prior)
kal_pre, _ = ratings.kalman(G, prior=prior)
qg = qb.qb_games(P, G, parse.load("players", seasons))
qbp, _, _ = qb.pregame(qg, G, qb.draft_priors())
tal = talent.table(seasons)
G2 = G.copy()
G2["wk"] = ratings.week_index(G2)
sides = features.side_frame(G2, snaps, finals, elo_pre, kal_pre, qbp, tal, None, None)
T = features.game_table(G2, sides)
T = weather.attach(T, weather.game_weather(G2, events, offline=True))
lgt = G.assign(t=G["home_pts"] + G["away_pts"]).groupby("season")["t"].mean()
T["lg_total"] = T["season"].map(lambda s: lgt.get(s - 1, lgt.get(s, 44.0)))
bt = model.backtest(T, S_now - 1)
bt, _ = model.add_blend(bt)
pickle.dump(dict(bt=bt, snaps=snaps, finals=finals), open(sys.argv[1], "wb"))
print(len(G), "games;", len(T), "table rows;", len(bt), "backtest rows")
