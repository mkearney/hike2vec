"""Do the new ratings see the future? Rebuild them from only the games before a date, and compare them with what the
backtest's table has for the games on that date.
usage: HIKE2VEC_LEAGUE=cfb python research/play_grades/hindsight.py STATE.pkl DATE [DATE ...]"""
import sys

import numpy as np
import pandas as pd
from lib import load

from hike2vec import grades, parse, pipeline, ratings
from hike2vec.config import COLLEGE

st = load(sys.argv[1])
T, G, P = st["T"], st["G"], st["P"]
prior = pipeline.level_prior(st["members"]) if COLLEGE else None
box = parse.load("players", range(int(G["season"].min()), int(G["season"].max()) + 1)) if COLLEGE else None
day = lambda d: pd.to_datetime(d["date"], utc=True).dt.tz_convert("America/New_York").dt.date.astype(str)  # noqa: E731

for date in sys.argv[2:]:
    g, t = G[day(G) < date], T[day(T) == date]
    S = int(t["season"].iloc[0])
    p = P[P["event_id"].isin(set(g["event_id"]))]
    states = {"kal": ratings.kalman(g, prior=prior)[1],
              **{k: v[1] for k, v in ratings.from_plays(g, grades.game_grades(g, p), prior).items()}}
    now = {(c, s): [ratings.latest(state, x, S, w)[0] for x, w in zip(t[f"{s}_team"], t["wk"])]
           for c, state in states.items() for s in "ab"}
    if COLLEGE:
        e = grades.experience(box[box["event_id"].isin(set(g["event_id"]))], g, S)[1]
        now |= {("exp", s): [e.get(x, np.nan) for x in t[f"{s}_team"]] for s in "ab"}
    gap = {}
    for (c, s), v in now.items():
        a, b = np.asarray(v, float), t[f"{s}_{c}"].to_numpy(float)
        assert (np.isnan(a) == np.isnan(b)).all(), (date, c)
        gap[c] = max(gap.get(c, 0.0), float(np.nanmax(np.abs(a - b), initial=0.0)))
    print(date, len(t), "games, biggest difference:", {c: f"{v:.1g}" for c, v in gap.items()}, flush=True)
