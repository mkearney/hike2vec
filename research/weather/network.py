"""The matchup network with weather: game weather as context, each team's climate shock, dome-outdoors,
altitude gap and surface mismatch as per-team inputs."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import common as exp
from hike2vec import model
from hike2vec.config import LEAGUE, FIRST_TEST_SEASON, FIRST_TRAIN_SEASON
T = pd.read_pickle(f"{exp.OUT}/T2_{LEAGUE}.pkl")
CTX = ["out", "cold", "hot", "wind", "rain", "snow"]
TEAM = ["coldshock", "heatshock", "domeout", "altgap", "surf"]


class NetX(model.Net):
    def __init__(self, ctx, team):
        self.ctx, self.team = ctx, team

    def fit(self, t, seeds=model.N_SEEDS):
        return super().fit(t, seeds)


ORIG_NET_X = model.net_X


def net_X(t, flip=False, ctx=(), team=()):
    base = ORIG_NET_X(t, flip)
    a, b = ("b", "a") if flip else ("a", "b")
    cols = [base]
    if team:
        cols += [np.column_stack([t[f"{a}_{c}"] for c in team]), np.column_stack([t[f"{b}_{c}"] for c in team])]
    if ctx:
        cols.append(t[list(ctx)].to_numpy(float))
    return np.column_stack(cols).astype(float)


def run(ctx, team):
    orig = ORIG_NET_X
    model.net_X = lambda t, flip=False: net_X(t, flip, ctx, team)
    try:
        done = T[T["margin"].notna()]
        out = []
        for S in range(FIRST_TEST_SEASON, 2026):
            tr = done[(done["season"] >= FIRST_TRAIN_SEASON) & (done["season"] < S)]
            te = done[done["season"] == S]
            m = model.Net().fit(tr)
            r = te[["season", "event_id", "margin"]].copy()
            r["pred"] = m.predict(te)
            out.append(r)
    finally:
        model.net_X = orig
    bt = pd.concat(out, ignore_index=True)
    bt["sigma"] = model.DEFAULT_SIGMA
    for S in sorted(bt["season"].unique()):
        prev = bt[bt["season"] < S]
        if len(prev) > 500:
            bt.loc[bt["season"] == S, "sigma"] = model.fit_sigma(prev["pred"], prev["margin"])
    bt["ll"] = model.log_loss(model.outcome(bt["margin"]), model.prob(bt["pred"], bt["sigma"]))
    return bt


base = run((), ())
print("net base", round(base["ll"].mean(), 4), flush=True)
for label, ctx, team in (("context weather", CTX, ()), ("team climate", (), TEAM), ("both", CTX, TEAM)):
    v = run(ctx, team)
    print(exp.compare(base, v, "net: " + label), flush=True)
