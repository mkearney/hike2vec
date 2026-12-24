"""How much of the backtest's score comes from hand-picked settings?

Somebody picked the settings behind the ratings, the quarterback values, and the training weights by looking at the backtest.
This draws random ones instead, and scores each set season by season. Then it lets the seasons before each test season pick
that season's set, which is all a search back then could have seen. The gap between that score and ours is about how much the
hand-picking flatters the published number.

usage: HIKE2VEC_LEAGUE=nfl python research/model_audit/settings.py STATE.pkl [draws per rating] [sets]
(research/play_grades/build.py makes the file. The NFL takes about a minute, and college about five.)"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from sklearn.linear_model import RidgeCV

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "play_grades"))
from lib import load      # noqa: E402

from hike2vec import grades, model, parse, pipeline, qb, ratings      # noqa: E402
from hike2vec.config import COLLEGE, FIRST_SEASON, FIRST_TRAIN_SEASON      # noqa: E402

CHOICES = {
    "elo": {"ELO_K": [12, 16, 20, 25, 30, 36], "ELO_HFA": [35, 48, 62, 75], "ELO_REVERT": [0.2, 0.3, 1 / 3, 0.45, 0.6]},
    "kal": {"obs_sd": [9, 11, 13, 15.5, 18], "week_sd": [0.4, 0.9, 1.2, 1.8, 2.5], "carry": [0.45, 0.65, 0.8, 0.9, 1.0],
            "season_sd": [2, 3, 4.5, 6, 8], "hfa": [1.5, 2, 2.5, 3]},
    "play": {"obs_sd": [7, 10, 13, 16], "week_sd": [0.5, 1, 1.5, 2.5], "carry": [0.5, 0.65, 0.8, 0.95], "season_sd": [2, 3, 5, 7]},
    "qb": {"K_SHRINK": [80, 150, 250, 400, 700], "DECAY": [0.4, 0.5, 0.6, 0.75, 0.9], "W_QBR": [0, 0.25, 0.5, 0.75, 1],
           "BASELINE_GAMES": [6, 8, 12, 16], "BASE_DECAY": [0.7, 0.8, 0.85, 0.95]}}
RECENT = [None, 0.7, 0.8, 0.9, 0.95]
SEASONS, FROM = range(model.FIRST_TEST_SEASON, 2027), 2017       # the search gets five seasons before it first picks
D = {}


def draw(job):
    """One rating's input columns (home minus away) with random settings; draw 0 is ours."""
    name, k = job
    rng = np.random.default_rng([list(CHOICES).index(name), k])
    pick = {n: rng.choice(v).item() for n, v in CHOICES[name].items()} if k else {}
    G, T, prior = D["G"], D["T"], D["prior"]
    home = lambda o, h, a: (o.set_index("event_id")[h] - o.set_index("event_id")[a]).reindex(T["event_id"]).to_numpy(float)  # noqa: E731
    if name == "kal":
        return job, [home(ratings.kalman(G, {**ratings.KAL, **pick}, prior)[0], "kal_h", "kal_a")]
    if name == "play":
        return job, [home(ratings.track(D["graded"], D["graded"]["play"], {**ratings.PLAY, **pick}, prior)[0], "h", "a")]
    module = ratings if name == "elo" else qb
    ours = {n: getattr(module, n) for n in pick}
    for n, v in pick.items():
        setattr(module, n, v)
    try:
        if name == "elo":                 # college's game model uses the season Elo
            own = ratings.SEASON_ELO if COLLEGE and not k else {}
            return job, [home(ratings.elo(G, prior, **own)[0], "elo_h", "elo_a") / 25]
        o = qb.pregame(D["qg"], G, qb.draft_priors())[0].set_index(["event_id", "team"])
        h, a = (o.loc[list(zip(T["event_id"], T[c]))] for c in ("home_id", "away_id"))
        return job, [h[c].to_numpy(float) - a[c].to_numpy(float) for c in ("qb_val", "qb_delta")]
    finally:
        for n, v in ours.items():
            setattr(module, n, v)


def score(set_):
    """A set's summed log loss in each test season, forecast season-ahead by the linear model."""
    X, y, S, names, recent = D["X"].copy(), D["y"], D["S"], D["names"], set_["recent"]
    for name, inputs in {"elo": ["d_elo_season" if COLLEGE else "d_elo"], "kal": ["d_kal"], "play": ["d_play"],
                         "qb": ["d_qb_val", "d_qb_delta"]}.items():
        for c, v in zip(inputs, D["drawn"][name, set_[name]]):
            X[:, names.index(c)] = v
    p, loss = np.full(len(y), np.nan), []
    for s in SEASONS:
        tr, te, prev = S < s, S == s, (S >= SEASONS[0]) & (S < s)
        sd = X[tr].std(0) + 1e-9
        w = None if recent is None else recent ** (S[tr].max() - S[tr])
        p[te] = RidgeCV(alphas=np.logspace(-1, 4, 11), fit_intercept=False).fit(X[tr] / sd, y[tr], sample_weight=w).predict(X[te] / sd)
        sigma = model.fit_sigma(p[prev], y[prev]) if prev.sum() > 500 else model.DEFAULT_SIGMA
        loss.append(model.log_loss(model.outcome(y[te]), model.prob(p[te], sigma)).sum())
    return loss


def main(path, draws=24, sets=300):
    st = load(path)
    G, T = st["G"], st["T"].drop_duplicates("event_id")
    T = T[T["margin"].notna() & (T["season"] >= FIRST_TRAIN_SEASON)].reset_index(drop=True)
    m = model.Linear().fit(T)
    D.update(G=G, T=T, prior=pipeline.level_prior(st["members"]) if COLLEGE else None, X=m._X(T), names=m.names(), y=T["margin"].to_numpy(float),
             S=T["season"].to_numpy(), graded=G.merge(grades.game_grades(G, st["P"]), on="event_id", how="left"),
             qg=qb.qb_games(st["P"], G, parse.load("players", range(FIRST_SEASON, st["S_now"] + 1))))
    del st
    with ProcessPoolExecutor(3) as ex:            # the workers share the tables by forking
        D["drawn"] = dict(ex.map(draw, [(n, k) for n in CHOICES for k in range(draws + 1)]))
    rng = np.random.default_rng(0)
    tries = [{**dict.fromkeys(CHOICES, 0), "recent": model.RECENT}] + [
        {**{n: int(rng.integers(0, draws + 1)) for n in CHOICES}, "recent": RECENT[rng.integers(len(RECENT))]} for _ in range(sets)]
    with ProcessPoolExecutor(3) as ex:
        L = np.array(list(ex.map(score, tries, chunksize=4)))
    n, yr = np.array([(D["S"] == s).sum() for s in SEASONS]), np.array(SEASONS)
    mean = lambda m: L[:, m].sum(1) / n[m].sum()      # noqa: E731
    a = mean(yr <= 2025)
    print(f"{SEASONS[0]}-2025: ours {a[0]:.5f}, {sets} random sets {a[1:].min():.5f} to {a[1:].max():.5f}, median {np.median(a[1:]):.5f}; "
          f"ours beats {100 * (a[1:] > a[0]).mean():.0f}%")
    R = L[1:]                                     # the search can't pick ours, which came from looking at every season
    picked = np.array([R[R[:, yr < s].sum(1).argmin(), i] for i, s in enumerate(yr) if s >= FROM])
    late, now = (yr >= FROM) & (yr <= 2025), yr == 2026
    print(f"{FROM}-2025: ours {mean(late)[0]:.5f}, picked on earlier seasons only {picked[:-1].sum() / n[late].sum():.5f}, best in hindsight {mean(late).min():.5f}")
    a = mean(now)
    print(f"2026: ours {a[0]:.5f}, picked on earlier seasons only {picked[-1] / n[now].sum():.5f}, median {np.median(a[1:]):.5f}; "
          f"ours beats {100 * (a[1:] > a[0]).mean():.0f}%")


if __name__ == "__main__":
    main(sys.argv[1], *(int(x) for x in sys.argv[2:]))
