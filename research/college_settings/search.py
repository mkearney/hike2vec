"""Which settings should college's ratings and quarterback values use?

The search starts from the settings college had before December 24, 2026. It tries every other value of every setting, keeps
the one change that helps most, and repeats until no change helps enough. It runs once for every season from 2017 on and sees
only the seasons before it. So each season is scored with settings picked by a search that had never seen it.

"unproven" is the one setting that starts empty. It adds an input, how unproven the starting quarterback is (qb.unproven), and
the search decides whether it's worth having.

usage: HIKE2VEC_LEAGUE=cfb python research/college_settings/search.py STATE.pkl [margin|totals] [LEAST]
(research/play_grades/build.py makes the file. LEAST is how much a change has to cut the squared miss per game to be worth
making, 0.1 unless given. It takes about five minutes.)"""
import sys
import warnings
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "play_grades"))
from lib import change, load      # noqa: E402

from hike2vec import grades, model, parse, pipeline, qb, ratings      # noqa: E402
from hike2vec.config import FIRST_SEASON, FIRST_TRAIN_SEASON      # noqa: E402

FROM = 2017                  # the search gets five test seasons before it first picks
WORKERS = 4
MARGIN = {                   # rating, setting: (what college had, what else to try)
    ("elo", "k"): (25, [18, 35, 45, 55, 70, 90]), ("elo", "home"): (62, [0, 20, 40]), ("elo", "revert"): (0.3, [0.5, 0.7, 0.8, 0.9, 1]),
    ("kal", "week_sd"): (1.2, [0.2, 0.3, 0.45, 0.6, 0.9, 1.6]), ("kal", "carry"): (0.9, [0.85, 0.95, 1]),
    ("kal", "season_sd"): (6, [3, 3.75, 4.5, 5.25, 7, 8]), ("kal", "hfa"): (2.5, [0, 1, 1.75]), ("kal", "init_sd"): (10, [8, 13, 17, 22, 28]),
    ("play", "week_sd"): (1.5, [0.2, 0.4, 0.8, 1.1, 2]), ("play", "carry"): (0.95, [0.7, 0.8, 0.85, 0.9, 1]),
    ("play", "season_sd"): (7, [3.5, 4.5, 5.5, 8.5, 10]), ("play", "init_sd"): (10, [8, 13, 17, 22, 30]),
    ("qb", "K_SHRINK"): (250, [60, 100, 150, 200, 325, 400, 500, 650]), ("qb", "DECAY"): (0.6, [0.4, 0.5, 0.7, 0.8, 0.9, 1]),
    ("qb", "W_QBR"): (0.5, [0, 0.1, 0.2, 0.3, 0.75]), ("qb", "BASELINE_GAMES"): (12, [8, 10, 16, 20, 26, 40]),
    ("qb", "BASE_DECAY"): (0.85, [0.8, 0.9, 0.95, 1]), ("qb", "PRIOR"): (-0.08, [-0.4, -0.3, -0.2, -0.14, -0.02]),
    ("qb", "unproven"): (None, [30, 60, 120, 250, 500])}
TOTALS = {
    ("scoring", "week_sd"): (1.2, [0, 0.3, 0.6, 0.9, 1.6, 2, 2.5]), ("scoring", "carry"): (0.7, [0.5, 0.6, 0.8, 0.9, 1]),
    ("scoring", "season_sd"): (6, [2.5, 3.5, 4.5, 7.5, 9, 11]), ("scoring", "init_sd"): (9, [5, 7, 12, 16, 22, 30]),
    ("pace", "week_sd"): (1, [0, 0.25, 0.5, 0.75, 1.3, 1.6, 2]), ("pace", "carry"): (0.7, [0.5, 0.6, 0.8, 0.9, 1]),
    ("pace", "season_sd"): (4.8, [2, 2.8, 3.8, 6, 7.5, 9]), ("pace", "init_sd"): (7.2, [4, 5.5, 9.5, 12.5, 17, 24])}
INPUTS = {"elo": ["d_elo_season"], "kal": ["d_kal"], "play": ["d_play"], "qb": ["d_qb_val", "d_qb_delta", "d_qb_new"],
          "scoring": ["scoring"], "pace": ["pace"]}
D = {}                       # the tables, filled before the workers fork


class Quarterbacks:
    """qb.pregame's bookkeeping done once, so the values for new settings take a fraction of a second."""

    def __init__(self, qg: pd.DataFrame, games: pd.DataFrame, most: int = 40):
        first = {(r.event_id, r.off): r.passer_id for r in qb.starters(qg).itertuples()}
        ended = {(r.event_id, r.off): r.passer_id for r in qb.starters(qg, "most").itertuples()}
        by_game = {k: list(zip(v.passer_id, v.db + v.runs, v.epa_rel + v.run_rel, v.qbr_n, v.qbr_rel)) for k, v in qg.groupby("event_id")}
        so_far, history, seen = defaultdict(dict), defaultdict(list), {}
        lines, self.me, self.key, self.known, past = [], [], [], [], []

        def line(pid, day, season):          # the number of the row that holds a quarterback's seasons as of that day
            if (pid, day) not in seen:
                seen[pid, day] = len(seen)
                lines.extend((seen[pid, day], season - s, *v) for s, v in so_far.get(pid, {}).items() if s <= season)
            return seen[pid, day]
        g = games[games["home_pts"].notna()].sort_values("date")
        for day, today in g.groupby(qb._day(g["date"])):
            sides = [(r, t) for r in today.itertuples() for t in (r.home_id, r.away_id)]
            for r, t in sides:
                pid = first.get((r.event_id, t))
                self.key.append((r.event_id, t))
                self.known.append(pid is not None)
                self.me.append(line(pid, day, r.season))
                past.append([line(p, day, r.season) for p in reversed(history[t][-most:])])
            for r in today.itertuples():
                for pid, *v in by_game.get(r.event_id, []):
                    so_far[pid][r.season] = tuple(np.add(so_far[pid].get(r.season, (0.0,) * 4), v))
            for r, t in sides:
                if ended.get((r.event_id, t)):
                    history[t].append(ended[r.event_id, t])
        lines = np.array(lines, float)
        self.n, self.row, self.ago, self.sums = len(seen), lines[:, 0].astype(int), lines[:, 1], lines[:, 2:]
        self.past = np.array([p + [-1] * (most - len(p)) for p in past])      # the latest start first
        self.known = np.array(self.known)

    def values(self, K_SHRINK, DECAY, W_QBR, BASELINE_GAMES, BASE_DECAY, PRIOR, unproven) -> pd.DataFrame:
        """qb_val, qb_delta, and qb_new for every team-game."""
        w = DECAY ** self.ago
        n, e, nq, eq = (np.bincount(self.row, w * v, self.n) for v in self.sums.T)
        v, vq = ((x + K_SHRINK * PRIOR) / (k + K_SHRINK) for x, k in ((e, n), (eq / qb.QBR_SCALE, nq)))
        v = np.where(nq > 0, (1 - W_QBR) * v + W_QBR * vq, v)
        H = self.past[:, :BASELINE_GAMES]
        w = (H >= 0) * BASE_DECAY ** np.arange(H.shape[1])
        me, some = v[self.me], w.sum(1) > 0
        usual = np.where(some, (w * v[H]).sum(1) / np.where(some, w.sum(1), 1), me)
        new = unproven / (n + unproven) if unproven else np.zeros(len(n))
        return pd.DataFrame({"qb_val": me, "qb_delta": np.where(self.known, me - usual, 0.0), "qb_new": new[self.me]},
                            index=pd.MultiIndex.from_tuples(self.key))


@lru_cache(maxsize=None)
def columns(name: str, picks: tuple) -> list[np.ndarray]:
    """One rating's inputs to the game model, for every game, with these settings."""
    p, G, T, prior = dict(picks), D["G"], D["T"], D["prior"]

    def both(o, h="h", a="a", sign=-1):
        o = o.set_index("event_id").reindex(T["event_id"])
        return (o[h] + sign * o[a]).fillna(0.0).to_numpy(float)
    if name == "elo":
        ratings.ELO_HFA = p["home"]
        return [both(ratings.elo(G, prior, p["k"], p["revert"])[0], "elo_h", "elo_a") / 25]
    if name == "kal":
        return [both(ratings.kalman(G, {**ratings.KAL, **p}, prior)[0], "kal_h", "kal_a")]
    if name == "play":
        return [both(ratings.track(G, G["play"], {**ratings.PLAY, **p}, prior)[0])]
    if name == "qb":
        v = D["qb"].values(**p)
        h, a = (v.loc[list(zip(T["event_id"], T[c]))].to_numpy() for c in ("home_id", "away_id"))
        return list((h - a).T)
    return [both(ratings.track(G, G[f"y_{name}"], {**D["base"][name], **p}, sign=1)[0], sign=1)]


def table(picks: tuple) -> np.ndarray:
    """The game model's inputs with these settings: ((rating, setting), value) pairs."""
    X, by = D["X"].copy(), defaultdict(list)
    for (name, setting), v in picks:
        by[name].append((setting, v))
    for name, p in by.items():
        for c, x in zip(INPUTS[name], columns(name, tuple(p))):
            X[:, D["names"].index(c)] = x
    return X


def ahead(X: np.ndarray, penalty: dict | None = None) -> tuple[np.ndarray, dict]:
    """Season-ahead forecasts. ``penalty``: each season's ridge penalty, or None to pick it as the site's models do."""
    y, S, center, p, used = D["y"], D["S"], D["center"], np.full(len(X), np.nan), {}
    for s in D["seasons"]:
        tr, te = S < s, S == s
        mu, sd = X[tr].mean(0) * center, X[tr].std(0) + 1e-9
        grid = D["alphas"] if penalty is None else [penalty[s]]
        m = RidgeCV(alphas=grid, fit_intercept=center).fit((X[tr] - mu) / sd, y[tr])
        p[te], used[s] = m.predict((X[te] - mu) / sd), float(m.alpha_)
    return p, used


def loss(picks: tuple) -> np.ndarray:
    """Each season's summed squared miss, from running sums of the seasons before it, with the penalties held."""
    X, y, S = table(picks), D["y"], D["S"]
    Z = np.column_stack([np.ones(len(X)), X])
    yrs = np.arange(S.min(), S.max() + 1)
    A = np.array([Z[S == s].T @ Z[S == s] for s in yrs]).cumsum(0)
    b = np.array([Z[S == s].T @ y[S == s] for s in yrs]).cumsum(0)
    out = []
    for s in D["seasons"]:
        G, v = A[s - S.min() - 1], b[s - S.min() - 1]
        mu = G[0, 1:] / G[0, 0]
        spread = G[1:, 1:] - G[0, 0] * np.outer(mu, mu)
        sd = np.sqrt(np.maximum(np.diag(spread) / G[0, 0], 0)) + 1e-9
        Q, q, at = (spread, v[1:] - mu * v[0], v[0] / G[0, 0]) if D["center"] else (G[1:, 1:], v[1:], 0.0)
        coef = np.linalg.solve(Q / np.outer(sd, sd) + D["penalty"][s] * np.eye(len(sd)), q / sd) / sd
        te = S == s
        out.append((((X[te] - mu * D["center"]) @ coef + at - y[te]) ** 2).sum())
    return np.array(out)


def search(choices: dict, folds: list[int], least: float, pool) -> dict[int, tuple]:
    """Each fold's settings, from the seasons before it. All the folds share the work, since they mostly try the same things."""
    seasons, n = np.array(D["seasons"]), np.array([(D["S"] == s).sum() for s in D["seasons"]])
    at = {s: tuple((k, ours) for k, (ours, _) in choices.items()) for s in folds}
    L, going = {}, set(folds)
    swap = lambda c, k, v: tuple((q, v if q == k else w) for q, w in c)  # noqa: E731
    while going:
        tries = {s: [at[s]] + [swap(at[s], k, v) for k, (ours, more) in choices.items() for v in [ours, *more] if v != dict(at[s])[k]] for s in going}
        need = [c for c in dict.fromkeys(c for t in tries.values() for c in t) if c not in L]
        L.update(zip(need, pool.map(loss, need, chunksize=4)))
        for s in list(going):
            before = seasons < s
            miss = [L[c][before].sum() / n[before].sum() for c in tries[s]]
            i = int(np.argmin(miss))
            if miss[0] - miss[i] < least:
                going.discard(s)
            else:
                at[s] = tries[s][i]
    return at


def prepare(path: str, what: str) -> None:
    st = load(path)
    G, T = st["G"], st["T"].drop_duplicates("event_id")
    T = T[T["margin"].notna() & (T["season"] >= FIRST_TRAIN_SEASON)].reset_index(drop=True)
    G = G.merge(grades.game_grades(G, st["P"]), on="event_id", how="left")
    if what == "margin":
        m = model.Linear().fit(T)
        D.update(y=T["margin"].to_numpy(float), center=False, alphas=np.logspace(-1, 4, 21),
                 qb=Quarterbacks(qb.qb_games(st["P"], G, parse.load("players", range(FIRST_SEASON, st["S_now"] + 1))), G))
        X, names = m._X(T), m.names()
    else:
        m = model.Total().fit(T)
        X, names = m._X(T), model.TOTAL_NAMES + m.wx
        above = lambda x: x - G["season"].map(lambda s, a=x.groupby(G["season"]).mean(): a.get(s - 1, a.get(s, np.nan)))  # noqa: E731
        G = G.assign(y_scoring=above((G["home_pts"] + G["away_pts"]).astype(float)), y_pace=above(G["plays"]))
        D.update(y=T["total"].to_numpy(float), center=True, alphas=np.logspace(-1, 3, 9), base={"scoring": ratings.SCORING, "pace": ratings.PACE})
    level = lambda c: [(st["members"].get(s) or {}).get(t, {}).get("level") for s, t in zip(T["season"], T[c])]  # noqa: E731
    D.update(G=G, T=T, S=T["season"].to_numpy(), X=X, names=names, prior=pipeline.level_prior(st["members"]),
             fbs=np.array([a == b == "FBS" for a, b in zip(level("home_id"), level("away_id"))]),
             seasons=list(range(model.FIRST_TEST_SEASON, int(T["season"].max()) + 1)))


def main(path: str, what: str = "margin", least: float = 0.1):
    warnings.filterwarnings("ignore")
    choices = {"margin": MARGIN, "totals": TOTALS}[what]
    prepare(path, what)
    start = tuple((k, ours) for k, (ours, _) in choices.items())
    was, D["penalty"] = ahead(table(start))
    y, S, last = D["y"], D["S"], D["seasons"][-1]
    folds = list(range(FROM, last + 2))                       # the last one sees every season
    with ProcessPoolExecutor(WORKERS) as pool:
        picked = search(choices, folds, least, pool)
    now = np.full(len(y), np.nan)
    for s in folds:
        new = {k: v for k, v in picked[s] if v != dict(start)[k]}
        print("next season" if s > last else s, " ".join(f"{a}.{b}={v}" for (a, b), v in new.items()) or "nothing changes")
        if s <= last:
            now[S == s] = ahead(table(picked[s]))[0][S == s]

    def losses(p):                                            # sigma comes from the seasons before, as in the backtest
        out = np.full(len(y), np.nan)
        for s in D["seasons"]:
            prev = (S < s) & ~np.isnan(p)
            sigma = model.fit_sigma(p[prev], y[prev]) if prev.sum() > 500 else model.DEFAULT_SIGMA
            out[S == s] = model.log_loss(model.outcome(y[S == s]), model.prob(p[S == s], sigma))
        return out
    now = np.where(np.isnan(now), was, now)
    for a, b in ((FROM, last - 1), (last, last), (FROM, last)):
        m = (S >= a) & (S <= b)
        print(f"{a} to {b}, each season with settings picked on the ones before it: typical miss {np.sqrt(((was - y)[m] ** 2).mean()):.2f} to "
              f"{np.sqrt(((now - y)[m] ** 2).mean()):.2f}, squared {change((now - y)[m] ** 2, (was - y)[m] ** 2, S[m], 2)}"
              + (f", log loss {change(losses(now)[m], losses(was)[m], S[m], 5)}" if what == "margin" else ""))
    if what == "margin":
        line, late = -D["T"]["home_line"].to_numpy(float), S >= FROM
        by = {"before": losses(was), "now": losses(now), "line": losses(line)}
        for name, g in (("two FBS teams", D["fbs"]), ("an FCS team", ~D["fbs"]), ("every game", np.ones(len(y), bool))):
            m = late & g
            u = m & ~np.isnan(line)
            print(f"{name}: typical miss {np.sqrt(((was - y)[m] ** 2).mean()):.2f} to {np.sqrt(((now - y)[m] ** 2).mean()):.2f} over {m.sum()} games. "
                  f"With a closing line ({u.sum()}), log loss " + ", ".join(f"{k} {v[u].mean():.4f}" for k, v in by.items())
                  + f"; now against the line {change(by['now'][u], by['line'][u], S[u])}")


if __name__ == "__main__":
    main(sys.argv[1], *sys.argv[2:3], *(float(x) for x in sys.argv[3:]))
