"""Scoring plays the play table gives no points, and plays it gives points that ESPN doesn't mark as scoring.
usage: HIKE2VEC_LEAGUE=nfl python research/qb_epa/scores.py   (run on the commit before and after the fix)"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
os.environ.setdefault("HIKE2VEC_TODAY", "2026-12-08")
from hike2vec import epa, parse, pipeline  # noqa: E402
from hike2vec.config import FIRST_SEASON, current_season  # noqa: E402

seasons = range(FIRST_SEASON, current_season() + 1)
G, _ = pipeline.load_games(pipeline.refresh(seasons, offline=True), seasons)
P = epa.prepare(parse.load("plays", seasons), G)
scr = P.kind.isin(["pass", "rush"]) & ~P.no_play
miss = scr & P.scoring & (P.pts_off == 0)
stray = scr & ~P.scoring & (P.pts_off != 0)
print("scoring plays with no points:", miss.groupby(P.season).sum().to_dict())
print("non-scoring plays with points:", stray.groupby(P.season).sum().to_dict())
