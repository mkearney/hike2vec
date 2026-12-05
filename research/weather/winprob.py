"""In-game win probability with the pregame expected total (season-ahead, with and without weather) as an input."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pickle
import numpy as np, pandas as pd
import common as exp
from hike2vec import winprob, parse, epa
from hike2vec.config import LEAGUE
T = pd.read_pickle(f"{exp.OUT}/T2_{LEAGUE}.pkl")
d = pickle.load(open(f"{exp.OUT}/T_{LEAGUE}.pkl", "rb"))
G = d["G"]
W = ["out", "cold", "hot", "wind", "rain", "snow", "elev_k"]
b0, _ = exp.run(T)
b1, _ = exp.run(T, None, W)
tot0 = pd.Series(b0["tpred"].to_numpy(), index=b0["event_id"].astype(str))
tot1 = pd.Series(b1["tpred"].to_numpy(), index=b1["event_id"].astype(str))
P = parse.load("plays", range(2008, 2026))
P = epa.prepare(P, G)
P = epa.add_epa(P, epa.load_model())
pre = winprob.pregame_margins()
F = winprob.frame(P[(P["season"] >= winprob.FIRST) & P["event_id"].isin(pre.index)], G, pre)
F["tot0"] = F["event_id"].map(tot0)
F["tot1"] = F["event_id"].map(tot1)
F = F[F["won"].notna() & F["tot0"].notna()]
print("plays", len(F), flush=True)
orig_F, orig_M = list(winprob.FEATURES), list(winprob.MONO)
res = {}
for label, extra in (("base", None), ("expected total, no weather", "tot0"), ("expected total, with weather", "tot1")):
    feats = orig_F + ([extra] if extra else [])
    winprob.FEATURES = feats
    winprob.MONO = orig_M + ([0] if extra else [])
    rows = []
    for s in range(winprob.FIRST_TEST, 2026):
        tr, te = F[F["season"] < s], F[F["season"] == s]
        m = winprob.fit(tr, feats)
        rows.append(pd.DataFrame({"season": s, "q": te["q"].to_numpy(), "event_id": te["event_id"].to_numpy(),
                                  "y": te["won"].to_numpy(), "p": m.predict_proba(te[feats].to_numpy(float))[:, 1]}))
    R = pd.concat(rows, ignore_index=True)
    R["ll"] = winprob._ll(R["y"].to_numpy(float), R["p"].to_numpy())
    res[label] = R
    print(label, round(R["ll"].mean(), 5), {f"Q{q}": round(R.loc[R.q == q, "ll"].mean(), 4) for q in (1, 2, 3, 4)}, flush=True)
base = res["base"]
for k in list(res)[1:]:
    # bootstrap over games, since plays within a game share an outcome
    dd = (res[k]["ll"] - base["ll"]).groupby(base["event_id"]).sum()
    n = len(base)
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(dd), (1000, len(dd)))
    v = dd.to_numpy()[idx].sum(1) / n * len(dd) / len(dd)
    bs = np.array([dd.to_numpy()[i].sum() for i in idx]) / n
    by = res[k].groupby("season")["ll"].mean() - base.groupby("season")["ll"].mean()
    print(k, "delta", round((res[k]["ll"] - base["ll"]).mean(), 5), "95% CI", np.round(np.quantile(bs, [0.025, 0.975]), 5), "seasons better", int((by < 0).sum()), "/", len(by))
