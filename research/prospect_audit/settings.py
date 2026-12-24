"""Picks the prospect models' settings on past seasons only, and compares them with the ones in use before the audit.

Every candidate forecasts each season from the seasons before it. Then each season's settings are the ones that did best
on the seasons before that one, so nothing is picked on the season it's graded on.

usage: HIKE2VEC_LEAGUE=cfb python research/prospect_audit/settings.py STATE.pkl drafted|pick|regular
       (build.py makes the file; the stages take about ten, one, and two minutes)"""
import os
import pickle
import sys
from multiprocessing import get_context
from pathlib import Path

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np      # noqa: E402
import pandas as pd      # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier as Trees, HistGradientBoostingRegressor as TreesR      # noqa: E402
from sklearn.linear_model import LogisticRegression, Ridge      # noqa: E402

from hike2vec import prospects as P      # noqa: E402

STAGE = sys.argv[2]
T = pickle.loads(Path(sys.argv[1]).read_bytes())["T"]
D = P.success_rows(T) if STAGE == "regular" else P.draft_rows(T)[lambda d: d["eligible"] & (d["drafted"] if STAGE == "pick" else True)]
GAP = P.WINDOW if STAGE == "regular" else 1                                # a class can teach once its answers are known
YEARS = range(2014, 2022) if STAGE == "regular" else range(P.FIRST_TEST, int(D["season"].max()) + 1)
y = {"drafted": D["drafted"], "regular": D["success"], "pick": pd.Series(P._pick_score(D["pick_now"].fillna(1)), index=D.index)}[STAGE]

OLD = {"drafted": dict(max_iter=400, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=40, l2_regularization=1.0),
       "pick": dict(max_iter=300, learning_rate=0.04, max_leaf_nodes=8, min_samples_leaf=20, l2_regularization=2.0)}
GRID = {"drafted": [(400, .05, 7, 40, 1.0), (400, .02, 15, 100, .3), (400, .02, 31, 100, .3), (400, .02, 31, 200, .3), (600, .02, 31, 200, .3), (400, .02, 63, 200, .3), (400, .02, 31, 200, .15)],
        "pick": [(100, .04, 8, 20, 1.0), (150, .03, 8, 20, .3), (300, .02, 8, 20, .3), (300, .02, 4, 20, .3), (300, .02, 8, 40, .2), (500, .01, 8, 20, .2)],
        "regular": [(200, .03, 7, 40, .3), (400, .03, 7, 40, .3), (700, .03, 7, 40, .3), (400, .03, 4, 40, .3), (400, .03, 15, 40, .3), (700, .03, 7, 40, .15)]}[STAGE]
LINEAR = {"drafted": (0.01, 0.02, 0.05), "pick": (100, 200, 500), "regular": (0.002, 0.005, 0.01, 0.05)}[STAGE]
SHARES = (0, .3, .5)                                                       # how much of the mix is the ridge


def fit(job):
    kind, k, Y = job
    tr, te = D["season"] <= Y - GAP, D["season"] == Y
    F = [c for c in P.FEATURES if D.loc[tr, c].nunique() > 1]
    if kind == "linear":
        m = P._glm(Ridge(alpha=k) if STAGE == "pick" else LogisticRegression(C=k, max_iter=4000))
    else:
        kw = OLD[STAGE] if k == "old" else dict(zip(("max_iter", "learning_rate", "max_leaf_nodes", "min_samples_leaf", "max_features"), k), early_stopping=False)
        m = (TreesR if STAGE == "pick" else Trees)(random_state=0, **{"l2_regularization": {"drafted": 1.0, "pick": 2.0, "regular": 5.0}[STAGE], **kw})
    m.fit(D.loc[tr, F], y[tr])
    out = m.predict(D.loc[te, F]) if STAGE == "pick" else P._odds(m.predict_proba(D.loc[te, F])[:, 1])
    return job, pd.Series(out, index=D.index[te])


def score(p):
    """Log loss of a chance, or the typical miss on where a player goes. Lower is better for both."""
    return float(np.sqrt(np.mean((p - y[p.index]) ** 2))) if STAGE == "pick" else P._ll(y[p.index], P._prob(p))


if __name__ == "__main__":
    first = [("trees", "old")] if STAGE in OLD else []
    keys = first + [("trees", g) for g in GRID] + [("linear", a) for a in LINEAR]
    with get_context("fork").Pool(os.cpu_count()) as pool:
        out = dict(pool.map(fit, [(*k, Y) for Y in reversed(YEARS) for k in keys], chunksize=1))
    mix = {(g, a, w): [score((1 - w) * out["trees", g, Y] + w * out["linear", a, Y]) for Y in YEARS] for g in GRID for a in LINEAR for w in (*SHARES, 1)}
    before = [score(out["trees", "old", Y]) for Y in YEARS] if first else mix[GRID[0], 0.05, 1]       # the old regular model was a ridge
    t = pd.DataFrame({k: v for k, v in mix.items() if k[2] < 1 or k[0] == GRID[0]}).T
    print(f"{STAGE}: before the audit {np.mean(before):.4f}. The best five in hindsight:")
    print(t.mean(axis=1).nsmallest(5).round(4).to_string())
    start = 3
    picked = [min(mix, key=lambda k: np.mean(mix[k][:i])) for i in range(start, len(YEARS))]
    use = {"drafted": ((400, .02, 31, 200, .3), 0.05, .3), "pick": ((300, .02, 8, 20, .3), 200, .3), "regular": ((400, .03, 7, 40, .3), 0.005, .5)}[STAGE]
    print(f"picked on earlier seasons only, {YEARS[start]} on: {np.mean([mix[k][i + start] for i, k in enumerate(picked)]):.4f}, in use now {np.mean(mix[use][start:]):.4f}, "
          f"before the audit {np.mean(before[start:]):.4f}")
    print("  picks:", dict(zip(list(YEARS)[start:], picked)))
    d = np.array(before) - np.array(mix[use])
    print(f"in use now: {np.mean(mix[use]):.4f}, better in {(d > 0).sum()} of {len(d)}, by {d.mean():.4f} (standard error {d.std(ddof=1) / len(d) ** 0.5:.4f})")
