"""Does the in-game win probability model overfit, and do its hand-picked settings matter?

First it scores plays the models have already seen against the same plays forecast season-ahead. A wide gap would mean they
memorize. Then it changes the trees' settings (winprob.PARAMS) one at a time, and the formula's share of the average, and
scores each version season-ahead. Regulation plays only, 2016 to 2025.

usage: HIKE2VEC_LEAGUE=nfl python research/model_audit/ingame.py STATE.pkl [workers]
(research/play_grades/build.py makes the file. The NFL takes about ten minutes, and college about an hour.)"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "play_grades"))
from lib import load      # noqa: E402

from hike2vec import winprob as wp      # noqa: E402

CHANGES = [{}, {"max_leaf_nodes": 8}, {"max_leaf_nodes": 32}, {"min_samples_leaf": 500}, {"min_samples_leaf": 8000}, {"max_iter": 100},
           {"max_iter": 400}, {"learning_rate": 0.025}, {"learning_rate": 0.1}, {"l2_regularization": 100.0}]
SHARES = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8)
SEASONS = range(wp.FIRST_TEST, 2026)
D = {}


def fitted(job):
    """The trees' log-odds and the formula's z for one season's plays, from a fit on ``train`` (seasons before that one, or
    every season through 2025)."""
    season, train, change = job
    F = D["F"]
    tr, te = F[F["season"] < train], F[F["season"] == season]
    with patch.dict(wp.PARAMS, change):
        trees = wp.fit(tr).decision_function(te[wp.FEATURES].to_numpy(float))
    return job, trees, None if change else wp.formula(te, wp.fit_formula(tr)).to_numpy()


def main(path, workers="3"):
    st = load(path)
    pre = wp.pregame_margins()
    P = st["P"].assign(season=lambda d: d["season"].astype(int))
    F = wp.frame(P[(P["season"] >= wp.FIRST) & P["event_id"].isin(pre.index)], st["G"], pre)
    D["F"] = F = F[F["won"].notna() & (F["ot"] == 0) & (F["season"] <= 2025)].reset_index(drop=True)
    del st, P
    jobs = [(s, s, c) for c in CHANGES for s in SEASONS] + [(s, 2026, {}) for s in SEASONS]
    with ProcessPoolExecutor(int(workers)) as ex:                     # the workers share the plays by forking
        got = [(s, t, tuple(c.items()), lo, z) for (s, t, c), lo, z in ex.map(fitted, jobs)]
    y = {s: F.loc[F["season"] == s, "won"].to_numpy(float) for s in SEASONS}
    ahead, seen = ({s: z for s, t, c, _, z in got if not c and (t == 2026) == late} for late in (False, True))
    loss = lambda p: np.concatenate([wp._ll(y[s], p[s]) for s in SEASONS])      # noqa: E731
    odds = lambda change, late=False: {s: lo for s, t, c, lo, _ in got if c == tuple(change.items()) and (t == 2026) == late}      # noqa: E731
    mix = lambda lo, z, share=wp.MIX: {s: wp.mix(lo[s], z[s], share) for s in SEASONS}      # noqa: E731
    ours = loss(mix(odds({}), ahead))
    print(f"{len(ours):,} plays. Season-ahead: {ours.mean():.5f}. Already seen: {loss(mix(odds({}, True), seen)).mean():.5f}")
    trees = lambda late: loss({s: wp.expit(lo) for s, lo in odds({}, late).items()}).mean()      # noqa: E731
    form = lambda z: loss({s: wp.ndtr(v) for s, v in z.items()}).mean()      # noqa: E731
    print(f"  the trees alone {trees(False):.5f} and {trees(True):.5f}, the formula alone {form(ahead):.5f} and {form(seen):.5f}")
    for c in CHANGES[1:]:
        lo = odds(c)
        alone = loss({s: wp.expit(v) for s, v in lo.items()}).mean()
        print(f"  {c}: {loss(mix(lo, ahead)).mean() - ours.mean():+.5f} (trees alone {alone - trees(False):+.5f})")
    print("  the formula's share:", {x: round(float(loss(mix(odds({}), ahead, x)).mean() - ours.mean()), 5) for x in SHARES})


if __name__ == "__main__":
    main(*sys.argv[1:])
