"""College follow-up: the two margin ideas that gained a little on their own (climate shock, and wind times each
team's passing and running edge), together, and with the weather the live site would actually have: a forecast for
the coming week (observed plus forecast-sized errors, as in totals.py) or the venue's normals. Run margins.py first."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as exp  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from hike2vec import model  # noqa: E402
from hike2vec.config import FIRST_TEST_SEASON, FIRST_TRAIN_SEASON, LEAGUE  # noqa: E402

T = pd.read_pickle(f"{exp.OUT}/T2_{LEAGUE}.pkl")
Tc = pd.read_pickle(f"{exp.OUT}/T2c_{LEAGUE}.pkl")
X = ["d_coldshock", "d_heatshock", "wind_pass", "wind_rush"]

# forecast-like weather: the same draws for every season
rng = np.random.default_rng(0)
Tn = T.copy()
out = ~T["indoor"]
Tn["wx_temp"] = T["wx_temp"] + rng.normal(0, 3, len(T))
Tn["wx_wind"] = np.clip(T["wx_wind"] + rng.normal(0, 3.5, len(T)), 0, None)
for c in ("rain", "snow"):
    Tn[f"wx_{c}"] = (2 / 3) * T[f"wx_{c}"].astype(float) + (1 / 3) * T[f"n_{c}"].fillna(0.1 if c == "rain" else 0.0)
F = exp.make(Tn)
Tn[F.columns] = F


def season_ahead(train, test, extra):
    done = train["margin"].notna()
    rows = []
    for S in range(FIRST_TEST_SEASON, 2026):
        tr = train[done & (train["season"] >= FIRST_TRAIN_SEASON) & (train["season"] < S)]
        te = test[test["margin"].notna() & (test["season"] == S)]
        m = exp.LinX(extra).fit(tr)
        r = te[["season", "event_id", "margin"]].copy()
        r["pred"] = m.predict(te)
        rows.append(r)
    bt = pd.concat(rows, ignore_index=True)
    bt["sigma"] = model.DEFAULT_SIGMA
    for S in sorted(bt["season"].unique()):
        prev = bt[bt["season"] < S]
        if len(prev) > 500:
            bt.loc[bt["season"] == S, "sigma"] = model.fit_sigma(prev["pred"], prev["margin"])
    bt["ll"] = model.log_loss(model.outcome(bt["margin"]), model.prob(bt["pred"], bt["sigma"]))
    return bt, m


base, _ = season_ahead(T, T, [])
print(LEAGUE, "base", round(base["ll"].mean(), 4))
for label, train, test, extra in (("climate shock + wind x edges, observed", T, T, X),
                                  ("climate shock + wind x edges, forecast-like", T, Tn, X),
                                  ("climate shock + wind x edges, normals", Tc, Tc, X),
                                  ("climate shock, normals", Tc, Tc, X[:2]),
                                  ("wind x edges, forecast-like", T, Tn, X[2:])):
    v, m = season_ahead(train, test, extra)
    print(exp.compare(base, v, label) | {"coef_last": np.round(m.coef[-len(extra):], 3).tolist()})
    by = v.groupby("season")["ll"].mean() - base.groupby("season")["ll"].mean()
    print("   by season:", " ".join(f"{s % 100:02d}:{x * 1e4:+.0f}" for s, x in by.items()), "(x 1e-4)")

# The site's forecast is a blend of the linear model and the network. Add the linear model's change (forecast-like
# weather) to the stored season-ahead blend, at the linear model's share, and grade it with the stored sigma.
from hike2vec.config import ARTIFACTS  # noqa: E402
v, _ = season_ahead(T, Tn, X)
delta = v.set_index("event_id")["pred"] - base.set_index("event_id")["pred"]
bt = pd.read_pickle(ARTIFACTS / "backtest.pkl").astype({"event_id": str})
bt = bt[bt["event_id"].isin(delta.index) & bt["margin"].notna()].copy()
bt["adj"] = bt["blend"] + (1 - bt["w_net"]) * bt["event_id"].map(delta)
y = model.outcome(bt["margin"])
l0 = model.log_loss(y, model.prob(bt["blend"], bt["sigma"]))
l1 = model.log_loss(y, model.prob(bt["adj"], bt["sigma"]))
d = np.asarray(l1 - l0)
lo, hi = model._boot_ci(d)
by = (pd.Series(l1, index=bt.index).groupby(bt["season"]).mean() - pd.Series(l0, index=bt.index).groupby(bt["season"]).mean())
print(f"site blend: {l0.mean():.4f} -> {l1.mean():.4f}, change {d.mean():+.5f} ({lo:+.5f} to {hi:+.5f}), "
      f"{(by < 0).sum()} of {len(by)} seasons better; mean |change in margin| {(bt['adj'] - bt['blend']).abs().mean():.2f}")
