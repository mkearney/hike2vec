# Research script. Inputs are the parquet files build_plays.py (college) and nfl_build.py (NFL) write to /tmp/bud.
import numpy as np, pandas as pd
R = pd.read_parquet("/tmp/bud/bt.parquet")
out = []
for v, d in R.groupby("var", sort=False):
    pred = np.zeros(len(d))
    for s in d.season.unique():
        tr, te = (d.season != s).to_numpy(), (d.season == s).to_numpy()
        X = np.c_[d.d, d.home]; b = np.linalg.lstsq(X[tr], d.margin.to_numpy()[tr], rcond=None)[0]
        pred[te] = X[te] @ b
    e2 = (d.margin.to_numpy() - pred) ** 2
    out.append(pd.DataFrame({"var": v, "season": d.season.values, "wk": d.wk.values, "e2": e2, "key": np.arange(len(d))}))
E = pd.concat(out)
base = E[E["var"] == E["var"].iloc[0]].set_index("key")
rng = np.random.default_rng(0)
print(f"{'version':36s} {'games':>6s} {'RMSE':>6s} {'wk3-6':>6s} {'wk7+':>6s} {'vs site MSE (95% CI)':>24s}")
for v, d in E.groupby("var", sort=False):
    d = d.set_index("key")
    diff = (d.e2 - base.e2).to_numpy()
    # bootstrap over season-weeks
    grp = d.season.astype(str) + "-" + d.wk.astype(str)
    gs = pd.Series(diff).groupby(grp.values).agg(["sum", "size"])
    bs = []
    for _ in range(1000):
        idx = rng.integers(0, len(gs), len(gs)); bs.append(gs["sum"].values[idx].sum() / gs["size"].values[idx].sum())
    lo, hi = np.percentile(bs, [2.5, 97.5])
    print(f"{v:36s} {len(d):6d} {np.sqrt(d.e2.mean()):6.2f} {np.sqrt(d.e2[d.wk<=6].mean()):6.2f} {np.sqrt(d.e2[d.wk>6].mean()):6.2f} {diff.mean():+7.2f} ({lo:+.2f}, {hi:+.2f})")
