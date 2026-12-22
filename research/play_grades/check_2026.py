"""One look at 2026, which no choice here was made on: this season's finished games, forecast by models fit through 2025.
usage: HIKE2VEC_LEAGUE=cfb python research/play_grades/check_2026.py score STATE.pkl OUT.pkl [REPO]   (once per version)
       python research/play_grades/check_2026.py compare OLD.pkl NEW.pkl"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def score(state: str, out: str, repo: str | None = None):
    sys.path.insert(0, repo or str(Path(__file__).resolve().parents[2]))
    from hike2vec import epa, model, winprob
    from hike2vec.config import ARTIFACTS, COLLEGE
    with open(state, "rb") as f:
        st = pickle.load(f)
    T = st["T"]
    t = T[(T["season"] == st["S_now"]) & T["margin"].notna()]
    M, blend = st["M_ahead"], json.loads((ARTIFACTS / "blend.json").read_text())
    margin = blend["w_net"] * M["net"].predict(t) + (1 - blend["w_net"]) * M["linear"].predict(t)
    g = t[["event_id", "stype", "margin", "total", "home_line", "total_line"]].assign(
        pred=margin, p=model.prob(margin, blend["sigma"]), pred_total=M["total"].predict(t))
    # win probability before every play, from the model fit on 2012 to 2025 and the forecasts above
    P = st["P"][st["P"]["event_id"].isin(g["event_id"])]
    if COLLEGE:
        P = winprob.college_ot(P, epa.load_model())
    F = winprob.frame(P, st["G"], pd.Series(margin, index=g["event_id"].astype(str)))
    F = F[F["won"].notna()].reset_index(drop=True)
    p = winprob.load().predict_proba(F[getattr(winprob, "INPUTS", winprob.FEATURES)].to_numpy(float))[:, 1]
    if COLLEGE:      # overtime's own model, as the browser has it
        ot, m = json.loads(winprob.LIVE_PATH.read_text())["ot"], (F["ot"] > 0).to_numpy()
        x = winprob.ot_frame(F[m])[ot["features"]].to_numpy(float) @ np.array(ot["coef"]) + ot["intercept"]
        p[m] = 1 / (1 + np.exp(-x))
    pd.to_pickle({"games": g, "plays": F[["event_id", "gsec", "q", "yl100", "down", "won"]].assign(p=p)}, out)


def compare(old: str, new: str):
    a, b = pd.read_pickle(old), pd.read_pickle(new)
    ll = lambda y, p: -(y * np.log(np.clip(p, 1e-6, 1)) + (1 - y) * np.log(np.clip(1 - p, 1e-6, 1)))  # noqa: E731
    g = a["games"].merge(b["games"][["event_id", "pred", "p", "pred_total"]], on="event_id", suffixes=("_old", "_new"))
    y = np.where(g["margin"] > 0, 1.0, np.where(g["margin"] < 0, 0.0, 0.5))

    def line(label, o, n, groups, root=False):
        d, u = n - o, np.unique(groups, return_inverse=True)[1]
        tot, c = np.bincount(u, d), np.bincount(u)
        ix = np.random.default_rng(0).integers(0, len(c), (4000, len(c)))
        m = tot[ix].sum(1) / c[ix].sum(1)
        f = (lambda x: np.sqrt(x.mean())) if root else (lambda x: x.mean())
        print(f"  {label}: {f(o):.4f} -> {f(n):.4f}, change {d.mean():+.5f} [{np.quantile(m, 0.025):+.5f}, {np.quantile(m, 0.975):+.5f}]"
              + (" in squared points" if root else ""))
    for nm, k in (("all games", np.ones(len(g), bool)), ("games with a line", g["home_line"].notna().to_numpy())):
        x, e = g[k], g.loc[k, "event_id"]
        print(f"{nm}: {len(x):,}")
        line("win probability log loss", ll(y[k], x["p_old"]), ll(y[k], x["p_new"]), e)
        line("margin miss (RMSE)", (x["pred_old"] - x["margin"]) ** 2, (x["pred_new"] - x["margin"]) ** 2, e, True)
        line("total miss (RMSE)", (x["pred_total_old"] - x["total"]) ** 2, (x["pred_total_new"] - x["total"]) ** 2, e, True)
        right = lambda c: np.mean((x[c] > 0.5) == (y[k] > 0.5))  # noqa: E731
        print(f"  picked the winner: {right('p_old'):.1%} -> {right('p_new'):.1%}")
    # a play listed twice in the old table counts once
    key = ["event_id", "gsec", "q", "yl100", "down"]
    q = a["plays"].drop_duplicates(key).merge(b["plays"].drop_duplicates(key)[key + ["p"]], on=key, suffixes=("_old", "_new"))
    print(f"in-game win probability: {len(q):,} plays in {q['event_id'].nunique():,} games")
    line("log loss per play", ll(q["won"], q["p_old"]), ll(q["won"], q["p_new"]), q["event_id"])


if __name__ == "__main__":
    {"score": score, "compare": compare}[sys.argv[1]](*sys.argv[2:])
