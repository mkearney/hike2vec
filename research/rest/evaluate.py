"""Does a "seed is locked" flag make the last regular-season week's forecasts better?

Uses season-ahead forecasts (every game 2012 to 2025 predicted by models trained only on earlier seasons) and
research/rest/locks.csv. The flag shifts the forecast margin by k points against each locked team. k is fitted two
ways: leaving out the test season, and from earlier seasons only.

The last week's forecasts come from last_week.csv, saved before the lock was an input to the linear model. The current
artifacts/nfl/backtest.pkl already has the lock in it, so testing on that measures only what's left over.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from hike2vec import model  # noqa: E402

SHIFT = -7.0     # the round number tested as a fixed shift

bt = pd.read_pickle(ROOT / "artifacts/nfl/backtest.pkl")
bt["a_team"], bt["b_team"] = bt["a_team"].astype(str), bt["b_team"].astype(str)
lk = pd.read_csv(ROOT / "research/rest/locks.csv", dtype={"team": str})
st = lk.set_index(["season", "team"])["status"]
fw = pd.read_csv(ROOT / "research/rest/last_week.csv", dtype={"a_team": str, "b_team": str}, float_precision="round_trip")
for s in "ab":
    k = list(zip(fw["season"], fw[f"{s}_team"]))
    fw[f"{s}_lock"] = [float(st[x] == "locked") for x in k]
    fw[f"{s}_out"] = [float(st[x] == "out") for x in k]
fw["d_lock"] = fw["a_lock"] - fw["b_lock"]
fw["d_out"] = fw["a_out"] - fw["b_out"]
fw["line"] = -fw["home_line"]
y = model.outcome(fw["margin"])

print(f"last-week games: {len(fw)}; with a locked team: {int((fw['d_lock'] != 0).sum())}; both locked: "
      f"{int(((fw['a_lock'] == 1) & (fw['b_lock'] == 1)).sum())}")


def team_view(flag):
    """Rows from the flagged team's side: its margin minus each forecast."""
    rows = []
    for s, sgn in (("a", 1), ("b", -1)):
        m = (fw[f"{s}_{flag}"] == 1) & (fw[f"{'b' if s == 'a' else 'a'}_{flag}"] == 0)
        d = fw[m]
        rows.append(pd.DataFrame({"season": d["season"], "margin": sgn * d["margin"], "blend": sgn * d["blend"],
                                  "line": sgn * d["line"], "won": np.where(sgn * d["margin"] > 0, 1.0, np.where(d["margin"] == 0, .5, 0.))}))
    return pd.concat(rows)


for flag in ("lock", "out"):
    v = team_view(flag)
    r_b, r_l = v["margin"] - v["blend"], (v["margin"] - v["line"]).dropna()
    lo, hi = model._boot_ci(r_b.to_numpy())
    print(f"{flag}: n={len(v)} won {v['won'].mean():.2f}, margin {v['margin'].mean():+.1f}, model said {v['blend'].mean():+.1f}, "
          f"line said {v['line'].mean():+.1f}; vs model {r_b.mean():+.1f} ({lo:+.1f} to {hi:+.1f}), vs line {r_l.mean():+.1f} (n={len(r_l)})")

# all other last-week teams and all earlier weeks, as a reference
oth = fw[(fw["d_lock"] == 0) & (fw["d_out"] == 0)]
print(f"other last-week games: blend error mean |res| {np.abs(oth['margin'] - oth['blend']).mean():.1f}")

# fitted shift k: margin = blend + k * d_lock (least squares on the residual)
def fit_k(d):
    x = d["d_lock"].to_numpy()
    return float((x * (d["margin"] - d["blend"])).sum() / max((x * x).sum(), 1))


v_lock = team_view("lock")
k_all = fit_k(fw)
res = {"seasons": [int(fw["season"].min()), int(fw["season"].max())], "teams": int(len(v_lock)),
       "won": float(v_lock["won"].mean()), "forecast": float(v_lock["blend"].mean()), "actual": float(v_lock["margin"].mean()),
       "k_fit": k_all, "shift": SHIFT}
print(f"k on all seasons: {k_all:+.2f} points")
for how in ("leave one season out", "earlier seasons only"):
    pred = fw["blend"].copy()
    ks = {}
    for S in sorted(fw["season"].unique()):
        tr = fw[fw["season"] != S] if how.startswith("leave") else fw[fw["season"] < S]
        ks[S] = fit_k(tr) if len(tr) and (tr["d_lock"] != 0).any() else 0.0
        m = fw["season"] == S
        pred[m] = fw.loc[m, "blend"] + ks[S] * fw.loc[m, "d_lock"]
    a = model.log_loss(y, model.prob(pred, fw["sigma"]))
    b = model.log_loss(y, model.prob(fw["blend"], fw["sigma"]))
    m = (fw["d_lock"] != 0).to_numpy()
    lo, hi = model._boot_ci((a - b)[m])
    lo2, hi2 = model._boot_ci(a - b)
    rm = lambda p: float(np.sqrt(((p - fw["margin"]) ** 2)[m].mean()))  # noqa: E731
    print(f"{how}: k from {min(ks.values()):+.1f} to {max(ks.values()):+.1f}")
    print(f"  games with a locked team (n={m.sum()}): log loss {b[m].mean():.4f} -> {a[m].mean():.4f} "
          f"({(a - b)[m].mean():+.4f}, {lo:+.4f} to {hi:+.4f}); RMSE {rm(fw['blend']):.2f} -> {rm(pred):.2f}")
    print(f"  all last-week games (n={len(fw)}): {(a - b).mean():+.4f} ({lo2:+.4f} to {hi2:+.4f})")
    print(f"  all backtest games (n={len(bt)}): {(a - b).sum() / len(bt):+.5f}")
    res["loso" if how.startswith("leave") else "forward"] = {
        "n": int(m.sum()), "before": float(b[m].mean()), "after": float(a[m].mean()), "lo": lo, "hi": hi}

# the line as benchmark in locked games
m = (fw["d_lock"] != 0) & fw["line"].notna()
d = fw[m]
ls = model.sigma_line(bt)
for nm, p in (("blend", model.prob(d["blend"], d["sigma"])), ("blend + k", model.prob(d["blend"] + k_all * d["d_lock"], d["sigma"])),
              ("line", model.prob(d["line"], ls))):
    print(f"  {nm:10s} log loss on locked games with a line (n={len(d)}): {model.log_loss(model.outcome(d['margin']), p).mean():.4f}")
# the shipped shift, fixed at SHIFT
m = (fw["d_lock"] != 0).to_numpy()
a = model.log_loss(y, model.prob(fw["blend"] + SHIFT * fw["d_lock"], fw["sigma"]))
b = model.log_loss(y, model.prob(fw["blend"], fw["sigma"]))
res["fixed"] = {"n": int(m.sum()), "before": float(b[m].mean()), "after": float(a[m].mean())}
print(f"fixed shift {SHIFT:+.0f}: {res['fixed']}")
fw.to_csv(ROOT / "research/rest/last_week.csv", index=False)
(ROOT / "artifacts/nfl/rest.json").write_text(json.dumps(res, indent=1) + "\n")
