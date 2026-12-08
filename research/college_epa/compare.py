"""Compare two season-ahead college backtests (build.py outputs): blend log loss, per season and overall.
usage: python research/college_epa/compare.py base.pkl new.pkl"""
import os, sys, pickle
os.environ["HIKE2VEC_LEAGUE"] = "cfb"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import numpy as np, pandas as pd
from hike2vec import model
a, b = (pickle.load(open(p, "rb"))["bt"] for p in sys.argv[1:3])
m = a.merge(b, on="event_id", suffixes=("_a", "_b"))
y = model.outcome(m["margin_a"])
def ll(k, s):
    return model.log_loss(y, model.prob(m[f"{k}_{s}"], m[f"sigma_{s}"]))
rng = np.random.default_rng(0)
for k in ("blend", "linear", "net", "points"):
    d = np.asarray(ll(k, "b") - ll(k, "a"))
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(1000)]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    line = m["home_line_a"].notna().to_numpy()
    early = (m["wk_a"] <= 6).to_numpy()
    rmse = lambda s: np.sqrt(np.mean((m["margin_a"] - m[f"{k}_{s}"]) ** 2))
    print(f"{k:7s} log loss {ll(k, 'a').mean():.4f} -> {ll(k, 'b').mean():.4f}  diff {d.mean():+.4f} ({lo:+.4f}, {hi:+.4f})"
          f"  with a line {d[line].mean():+.4f}  weeks 1-6 {d[early].mean():+.4f}  RMSE {rmse('a'):.2f} -> {rmse('b'):.2f}")
d = pd.Series(np.asarray(ll("blend", "b") - ll("blend", "a")))
per = d.groupby(m["season_a"].to_numpy()).mean()
print("blend by season:", " ".join(f"{s} {v:+.4f}" for s, v in per.items()), f"| better in {(per < 0).sum()} of {len(per)}")
