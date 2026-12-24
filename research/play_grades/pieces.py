"""What each piece of the game forecast adds: take one out of the linear or totals model, refit season-ahead, and see how
much worse it gets.
usage: HIKE2VEC_LEAGUE=cfb python research/play_grades/pieces.py STATE.pkl"""
import sys

import numpy as np
import pandas as pd
from lib import SEASONS, ahead, change, load, margin_loss

from hike2vec import grades, model, ratings
from hike2vec.config import COLLEGE

st = load(sys.argv[1])
T, G, P = st["T"], st["G"], st["P"]
G = G[G["home_pts"].notna()]
prior = None
if COLLEGE:
    from hike2vec import pipeline
    prior = pipeline.level_prior(st["members"])


def alone(games, y, K, prior=None):
    """ratings.track without the ties between teams: a result moves only the two teams that played."""
    g = games.assign(obs=np.asarray(y, float)).sort_values("date")
    M, V, last, rows = {}, {}, {}, []
    for r, wk in zip(g.itertuples(), ratings.week_index(g)):
        for t in (r.home_id, r.away_id):
            mu = ratings.level(prior, t, r.season)
            if t not in M:
                M[t], V[t] = mu, K["init_sd"] ** 2
            elif last[t][0] != r.season:
                M[t], V[t] = mu + (M[t] - mu) * K["carry"], V[t] * K["carry"] ** 2 + K["season_sd"] ** 2
            else:
                V[t] += K["week_sd"] ** 2 * (wk - last[t][1])
            last[t] = (r.season, wk)
        h, a = r.home_id, r.away_id
        rows.append((r.event_id, M[h], M[a]))
        if not np.isnan(r.obs):
            s2 = V[h] + V[a] + K["obs_sd"] ** 2
            e = (r.obs - M[h] + M[a]) / s2
            M[h], M[a], V[h], V[a] = M[h] + V[h] * e, M[a] - V[a] * e, V[h] - V[h] ** 2 / s2, V[a] - V[a] ** 2 / s2
    return pd.DataFrame(rows, columns=["event_id", "h", "a"])


def put(T, **new):
    """T with a rating swapped: name=(event_id, h, a)."""
    T = T.copy()
    for c, pre in new.items():
        p = pre.set_index("event_id")
        for side, k in (("a", "h"), ("b", "a")):
            T[f"{side}_{c}"] = T["event_id"].map(p[k]).fillna(T[f"{side}_{c}"])
    return T


def zero(T, *cols):
    return T.assign(**{f"{s}_{c}": 0.0 for s in "ab" for c in cols})


EIGHT = tuple(g + p + s for p in ("", "p_") for s in ("pts", "epa") for g in ("", "g*"))    # this and last season's


def linear(stats=model.LIN_STATS):
    def make():
        m = model.Linear()
        m.stats = stats
        return m
    return make


GR = grades.game_grades(G, P).set_index("event_id").reindex(G["event_id"]).reset_index()
net = (G["home_pts"] - G["away_pts"] - np.where(G["neutral"].fillna(False).astype(bool), 0.0, ratings.KAL["hfa"])).to_numpy(float)
kal = lambda K: ratings.track(G, net, K, prior)[0]  # noqa: E731


def without_part(k):
    parts = grades.PARTS
    grades.PARTS = {x: v for x, v in parts.items() if x != k}
    try:
        return ratings.track(G, grades.game_grades(G, P).set_index("event_id").reindex(G["event_id"])["play"], ratings.PLAY, prior)[0]
    finally:
        grades.PARTS = parts


if __name__ == "__main__":
    full = ahead(T, linear())
    L = margin_loss(full)
    line = full["home_line"].notna().to_numpy()
    print(f"margin, {len(full):,} games: log loss {L.mean():.5f}, RMSE {np.sqrt(((full['pred'] - full['margin']) ** 2).mean()):.2f}")
    tests = {"the play grade": lambda: ahead(zero(T, "play"), linear()),
             "ties between teams (past opponents)": lambda: ahead(put(
                 T, kal=alone(G, net, ratings.KAL, prior), play=alone(G, GR["play"], ratings.PLAY, prior)), linear())}
    if COLLEGE:
        tests |= {"experience": lambda: ahead(zero(T, "exp"), linear()),
                  "90 percent carry-over (70 instead)": lambda: ahead(put(T, kal=kal({**ratings.KAL, "carry": 0.7})), linear()),
                  "last season's EPA rating": lambda: ahead(T, linear(()))}
    tests |= {"dropping the other points and EPA ratings": lambda: ahead(T, linear(EIGHT))}
    tests |= {f"the grade's {k} part": lambda k=k: ahead(put(T, play=without_part(k)), linear()) for k in grades.PARTS}
    for nm, f in tests.items():
        r = f()
        d = margin_loss(r)
        print(f"  without {nm}: {change(d, L, full['season'])}; games with a line {np.mean((d - L)[line]):+.4f}", flush=True)
    tot = ahead(T, model.Total)
    sq = lambda r: ((r["pred"] - r["total"]) ** 2).to_numpy()  # noqa: E731
    print(f"total: RMSE {np.sqrt(sq(tot).mean()):.3f}")
    for nm, cols in {"scoring rating": ("scoring",), "pace rating": ("pace",), "EPA": ("epa_o", "epa_d"), "starting quarterbacks": ("qb_val",),
                     "gap between the teams": ("kal",)}.items():
        r = ahead(zero(T, *cols), model.Total)
        by = pd.Series(sq(r) - sq(tot)).groupby(tot["season"]).mean()
        print(f"  without {nm}: RMSE {np.sqrt(sq(r).mean()):.3f}, worse in {(by > 0).sum()} of {len(SEASONS)} seasons", flush=True)
