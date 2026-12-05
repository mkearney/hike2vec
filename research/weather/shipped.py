"""The shipped code path, season-ahead: weather.game_weather and weather.attach on the modelling table, then the
shipped Linear and Total classes with and without their weather inputs. Test seasons use observed weather, and again
with forecast-sized errors (as in totals.py). The linear model's change is also added to the stored season-ahead
blend at its share, as in college.py."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as exp  # noqa: E402
import pickle  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from hike2vec import geo, model, weather  # noqa: E402
from hike2vec.config import ARTIFACTS, COLLEGE, FIRST_TEST_SEASON, FIRST_TRAIN_SEASON, LEAGUE  # noqa: E402

d = pickle.load(open(f"{exp.OUT}/T_{LEAGUE}.pkl", "rb"))
if COLLEGE:
    geo.set_college_homes(d["G"])
gw = weather.game_weather(d["G"], d["events"], offline=True)
print(LEAGUE, gw["source"].value_counts().to_dict())
v = weather.venue_info(d["G"], d["events"])
v["lon"] = [x[1] if x else np.nan for x in v["loc"]]
nn = weather.lookup_normals(pd.read_parquet(weather.NORMALS), v["station"], v["date"], v["season"], v["lon"].fillna(-90))
nn.index = v["event_id"].astype(str).to_numpy()
rng = np.random.default_rng(0)
fc = gw.copy()
fc["temp"] = fc["temp"] + rng.normal(0, 3, len(fc))
fc["wind"] = np.clip(fc["wind"] + rng.normal(0, 3.5, len(fc)), 0, None)
for c in ("rain", "snow"):
    fc[c] = (2 / 3) * fc[c].astype(float) + (1 / 3) * fc["event_id"].map(nn[c]).fillna(weather.DEFAULT[c]).to_numpy()
T = weather.attach(d["T"], gw)
Tf = weather.attach(d["T"], fc)
T0 = T.drop(columns=weather.WX + weather.MATCHUP)
print("linear weather inputs:", model.LIN_WX or "none")

rows = []
for S in range(FIRST_TEST_SEASON, 2026):
    tr = T[(T["season"] >= FIRST_TRAIN_SEASON) & (T["season"] < S) & T["margin"].notna()]
    lin1, lin0 = model.Linear().fit(tr), model.Linear().fit(tr.drop(columns=weather.MATCHUP))
    tot1, tot0 = model.Total().fit(tr), model.Total().fit(tr.drop(columns=weather.WX))
    te, tf, t0 = (X[(X["season"] == S) & X["margin"].notna()] for X in (T, Tf, T0))
    rows.append(pd.DataFrame({"season": S, "event_id": te["event_id"].astype(str).to_numpy(), "margin": te["margin"].to_numpy(),
                              "total": te["total"].to_numpy(), "lin0": lin0.predict(t0), "lin1": lin1.predict(te),
                              "lin1f": lin1.predict(tf), "tot0": tot0.predict(t0), "tot1": tot1.predict(te),
                              "tot1f": tot1.predict(tf)}))
r = pd.concat(rows, ignore_index=True)
r.to_pickle(f"{exp.OUT}/shipped_{LEAGUE}.pkl")     # people.py uses it
for k in ("tot1", "tot1f"):
    dm = ((r["total"] - r[k]) ** 2 - (r["total"] - r["tot0"]) ** 2).to_numpy()
    lo, hi = model._boot_ci(dm)
    print(f"totals {k}: RMSE {np.sqrt(((r['total'] - r['tot0']) ** 2).mean()):.3f} -> {np.sqrt(((r['total'] - r[k]) ** 2).mean()):.3f}, "
          f"MSE change {dm.mean():+.2f} ({lo:+.2f} to {hi:+.2f})")
if model.LIN_WX:
    bt = pd.read_pickle(ARTIFACTS / "backtest.pkl").astype({"event_id": str})
    bt = bt[bt["margin"].notna()].merge(r[["event_id", "lin0", "lin1", "lin1f"]], on="event_id")
    y = model.outcome(bt["margin"])
    for k in ("lin1", "lin1f"):
        sig = bt["sigma"]
        l0 = model.log_loss(y, model.prob(bt["lin0"], sig))
        l1 = model.log_loss(y, model.prob(bt[k], sig))
        b0 = model.log_loss(y, model.prob(bt["blend"], sig))
        b1 = model.log_loss(y, model.prob(bt["blend"] + (1 - bt["w_net"]) * (bt[k] - bt["lin0"]), sig))
        for name, a, b in (("linear", l0, l1), ("site blend", b0, b1)):
            dd = np.asarray(b - a)
            lo, hi = model._boot_ci(dd)
            by = pd.Series(dd).groupby(bt["season"].to_numpy()).mean()
            print(f"{name} ({k}): {np.mean(a):.4f} -> {np.mean(b):.4f}, change {dd.mean():+.5f} ({lo:+.5f} to {hi:+.5f}), "
                  f"{(by < 0).sum()} of {len(by)} seasons better")
    m = model.Linear().fit(T[(T["season"] >= FIRST_TRAIN_SEASON) & T["margin"].notna()])
    print("weather coefficients (all seasons):", dict(zip(model.LIN_WX, np.round(m.coef[len(model.LIN_NAMES):], 3))))
