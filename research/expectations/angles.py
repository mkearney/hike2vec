"""More angles on the same question: does a coach, team, or quarterback keep beating expectations in one situation?

evaluate.py only splits games by the size of the line. This runs the same forward test for a list of situations
(home or away, division games, rest, primetime, after a loss, late season, playoffs, cold, and more), against the
closing spread, the hike2vec forecast, and the closing total.

For each situation and each kind of entity, every side-game gets two shrunk averages of strictly earlier residuals:
the entity's overall average, and its average in the same state of that situation (for example, coming off a bye or
not). The game-level input is home minus away for spreads and forecasts, and home plus away for totals. Slopes are
fitted on earlier seasons only. The score is the change in mean squared error on games where at least one side is in
the situation, against the overall average alone (does the situation add anything) and against predicting zero.

Run: python research/expectations/angles.py
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evaluate as ev  # noqa: E402

K = 100
WHO = ("coach", "team", "qb")
rng = np.random.default_rng(1)


def load_sides() -> pd.DataFrame:
    g = ev.load()
    t = ev.sides(g)
    hg = g.set_index("gi")
    for c in ("gametime", "weekday", "div_game", "week", "game_type", "roof", "temp", "total", "total_line"):
        t[c] = t["gi"].map(hg[c])
    t["rest"] = np.where(t["home"], t["gi"].map(hg["home_rest"]), t["gi"].map(hg["away_rest"]))
    t["opp_rest"] = np.where(t["home"], t["gi"].map(hg["away_rest"]), t["gi"].map(hg["home_rest"]))
    t["r_total"] = t["total"] - t["total_line"]
    # the side's previous game (same team, same season)
    t = t.sort_values(["team", "gi"])
    prev = t.groupby(["team", "season"])
    t["prev_margin"] = prev["margin"].shift()
    t["prev_rline"] = prev["r_line"].shift()
    t = t.sort_values(["gi", "home"], ascending=[True, False]).reset_index(drop=True)
    first_wk = t["week"] == 1
    A = {
        "line: big underdog (6+)": t["sit"] == "big_dog",
        "line: underdog": t["sit"] == "dog",
        "line: favorite": t["sit"] == "fav",
        "line: big favorite (6+)": t["sit"] == "big_fav",
        "home": t["home"],
        "away": ~t["home"],
        "road favorite": ~t["home"] & (t["line"] > 0),
        "home underdog": t["home"] & (t["line"] < 0),
        "division game": t["div_game"] == 1,
        "off a bye": (t["rest"] >= 12) & ~first_wk,
        "short week": t["rest"] <= 5,
        "rest edge 3+ days": (t["rest"] - t["opp_rest"] >= 3) & ~first_wk,
        "primetime": t["gametime"].fillna("13:00") >= "19:00",
        "after a loss": t["prev_margin"] < 0,
        "after a 14+ point loss": t["prev_margin"] <= -14,
        "after a 14+ point win": t["prev_margin"] >= 14,
        "after failing to cover": t["prev_rline"] < 0,
        "after covering by 10+": t["prev_rline"] >= 10,
        "week 13 or later": (t["week"] >= 13) & (t["game_type"] == "REG"),
        "playoffs": t["game_type"] != "REG",
        "cold (35 F or less, outdoors)": (t["temp"] <= 35) & ~t["roof"].isin(["dome", "closed"]),
    }
    for k, v in A.items():
        t[f"A:{k}"] = v.fillna(False).astype(bool).to_numpy()
    return t, list(A)


def features(t: pd.DataFrame, r: str, state: np.ndarray) -> dict:
    """Shrunk averages of strictly earlier residuals: overall and in the same state, per entity."""
    S, N = defaultdict(float), defaultdict(int)
    out = {f"{w}_{s}": np.zeros(len(t)) for w in WHO for s in ("all", "sit")}
    gi, res = t["gi"].to_numpy(), t[r].to_numpy()
    vals = {w: t[w].to_numpy() for w in WHO}
    i, n = 0, len(t)
    while i < n:
        j = i + 1
        while j < n and gi[j] == gi[i]:
            j += 1
        for x in range(i, j):
            for w in WHO:
                key = vals[w][x]
                out[f"{w}_all"][x] = S[(w, key)] / (N[(w, key)] + K)
                out[f"{w}_sit"][x] = S[(w, key, state[x])] / (N[(w, key, state[x])] + K)
        for x in range(i, j):
            if res[x] == res[x]:
                for w in WHO:
                    key = vals[w][x]
                    if key == key:
                        S[(w, key)] += res[x]; N[(w, key)] += 1
                        S[(w, key, state[x])] += res[x]; N[(w, key, state[x])] += 1
        i = j
    return out


def fwd(X: np.ndarray, y: np.ndarray, season: np.ndarray, first: int) -> np.ndarray:
    pred = np.full(len(y), np.nan)
    for S in range(first, ev.LAST + 1):
        tr, te = season < S, season == S
        if te.any() and tr.sum() > 50:
            b = np.linalg.lstsq(X[tr], y[tr], rcond=None)[0]
            pred[te] = X[te] @ b
    return pred


def run(t, angles, r, first, combine):
    h = t["home"].to_numpy()
    y = t.loc[h, r].to_numpy() if r != "r_total" else t.loc[h, "r_total"].to_numpy()
    season = t.loc[h, "season"].to_numpy()
    rows = []
    for a in angles:
        st = t[f"A:{a}"].to_numpy()
        f = features(t, r if r != "r_total" else "r_total", st)
        G = {c: combine(v[h], v[~h]) for c, v in f.items()}
        on = (st[h] | st[~h]) & ~np.isnan(y)
        for w in WHO:
            X1 = np.c_[G[f"{w}_all"]]
            X2 = np.c_[G[f"{w}_all"], G[f"{w}_sit"]]
            ok = ~np.isnan(y)
            p1 = fwd(X1[ok], y[ok], season[ok], first)
            p2 = fwd(X2[ok], y[ok], season[ok], first)
            m = on[ok] & ~np.isnan(p2)
            yy = y[ok][m]
            d_vs_all = (yy - p2[m]) ** 2 - (yy - p1[m]) ** 2
            d_vs_zero = (yy - p2[m]) ** 2 - yy ** 2
            lo, hi = ev.model._boot_ci(d_vs_all)
            lo0, hi0 = ev.model._boot_ci(d_vs_zero)
            # does the in-situation average agree across even and odd seasons (side level, entities with 10+ games)
            d = t[st & t[r].notna() & t[w].notna()]
            hh = d.assign(half=d["season"] % 2).groupby([w, "half"])[r].agg(["mean", "size"]).unstack("half")
            hh = hh[(hh[("size", 0)] >= 5) & (hh[("size", 1)] >= 5)]
            rho = float(np.corrcoef(hh[("mean", 0)], hh[("mean", 1)])[0, 1]) if len(hh) > 5 else np.nan
            rows.append({"target": r, "angle": a, "who": w, "games": int(m.sum()), "mse": float((yy ** 2).mean()),
                         "vs_all": float(d_vs_all.mean()), "vs_all_lo": lo, "vs_all_hi": hi,
                         "vs_zero": float(d_vs_zero.mean()), "vs_zero_lo": lo0, "vs_zero_hi": hi0,
                         "split_r": rho, "split_groups": int(len(hh))})
            x = rows[-1]
            print(f"{r:8s} {a:30s} {w:5s} n={x['games']:5d} +sit {x['vs_all']:+.3f} ({lo:+.3f} to {hi:+.3f})  "
                  f"vs zero {x['vs_zero']:+.3f} ({lo0:+.3f} to {hi0:+.3f})  split r {rho:+.2f} ({x['split_groups']})", flush=True)
    return rows


def main():
    t, angles = load_sides()
    rows = []
    rows += run(t, angles, "r_line", 2005, lambda a, b: a - b)
    rows += run(t, angles, "r_model", 2015, lambda a, b: a - b)
    rows += run(t, angles, "r_total", 2005, lambda a, b: a + b)
    df = pd.DataFrame(rows)
    df.to_csv(HERE / "angles.csv", index=False, float_format="%.4f")
    for r, d in df.groupby("target"):
        help_ = ((d["vs_all_hi"] < 0)).sum()
        hurt = ((d["vs_all_lo"] > 0)).sum()
        print(f"{r}: {len(d)} tests; situation clearly helped in {help_}, clearly hurt in {hurt} "
              f"(chance alone gives about {0.025 * len(d):.1f} of each)")


if __name__ == "__main__":
    main()
