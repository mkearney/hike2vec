"""Do some coaches, teams, or quarterbacks keep beating (or missing) expectations, overall or as big underdogs?

Two kinds of expectation. The first is the closing spread (games.csv.gz, 1999 to 2025, every NFL game). The second
is the hike2vec forecast from the season-ahead backtest (artifacts/nfl/backtest.pkl, 2012 to 2025). A residual is
the side's final margin minus what was expected. The theory says a coach's past residuals, overall or in one
situation, predict his next ones.

Three tests:
1. Is a record like Vrabel's 11-8 as a 6+ point underdog rare among all coaches with that many such games?
2. Variance components: how much of the spread in residuals across coaches (teams, quarterbacks) is more than chance?
3. Forward prediction: before each game, each side's shrunk average of earlier residuals (overall, and in the same
   line situation). The slope is fitted on earlier seasons only. Does it beat predicting zero on later games?

games.csv.gz is a column subset of nflverse's games.csv (github.com/nflverse/nfldata).
Run: python research/expectations/evaluate.py
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from hike2vec import model  # noqa: E402

BIG = 6.0                      # a big underdog gets 6 or more points
KS = (25, 50, 100, 200, 400)   # shrinkage: prior games' worth of zero residual added to each average
LAST = 2025                    # last full season
rng = np.random.default_rng(0)


def bucket(line):
    """Line from the side's view (negative = underdog)."""
    return np.select([line <= -BIG, line < 0, line < BIG], ["big_dog", "dog", "fav"], "big_fav")


def load() -> pd.DataFrame:
    g = pd.read_csv(HERE / "games.csv.gz")
    g = g[g["result"].notna() & (g["season"] <= LAST)].copy()
    g["espn"] = g["espn"].astype("Int64").astype(str)
    bt = pd.read_pickle(ROOT / "artifacts/nfl/backtest.pkl")[["event_id", "blend", "sigma"]]
    g = g.merge(bt, left_on="espn", right_on="event_id", how="left")   # backtest's a side is the home team
    g = g.sort_values(["gameday", "game_id"]).reset_index(drop=True)
    g["gi"] = np.arange(len(g))
    return g


def sides(g: pd.DataFrame) -> pd.DataFrame:
    """One row per team per game, from that team's view."""
    out = []
    for s, o, sg in (("home", "away", 1), ("away", "home", -1)):
        d = pd.DataFrame({"gi": g["gi"], "season": g["season"], "home": sg == 1, "team": g[f"{s}_team"],
                          "coach": g[f"{s}_coach"], "qb": g[f"{s}_qb_id"], "margin": sg * g["result"],
                          "line": sg * g["spread_line"], "fc": sg * g["blend"]})
        out.append(d)
    t = pd.concat(out, ignore_index=True)
    t["team"] = t["team"].replace({"OAK": "LV", "SD": "LAC", "STL": "LA"})   # franchises, not cities
    t["sit"] = bucket(t["line"])
    t["r_line"] = t["margin"] - t["line"]
    t["r_model"] = t["margin"] - t["fc"]
    return t.sort_values(["gi", "home"], ascending=[True, False]).reset_index(drop=True)


# ---------------------------------------------------------------- 1. how rare is 11-8?
def rarity(t: pd.DataFrame) -> dict:
    sig = model.sigma_line(pd.DataFrame({"home_line": -t["line"], "margin": t["margin"]}))
    d = t[t["sit"] == "big_dog"].copy()
    d["p"] = model.prob(d["line"], sig)
    d["w"] = model.outcome(d["margin"])
    c = d.groupby("coach").agg(n=("w", "size"), wins=("w", "sum"), exp=("p", "sum"), ats=("r_line", "mean"))
    c = c[c["n"] >= 15]
    c["excess"] = c["wins"] - c["exp"]
    vr = c.loc["Mike Vrabel"]
    # how many coaches with 15+ such games would beat Vrabel's excess wins if no coach had any skill
    sims = []
    for _ in range(2000):
        wins = d.assign(s=rng.random(len(d)) < d["p"]).groupby("coach")["s"].sum()[c.index]
        sims.append(((wins - c["exp"]) >= vr["excess"]).sum())
    sims = np.array(sims)
    res = {"sigma_line": sig, "coaches_15plus": int(len(c)), "vrabel": {k: float(v) for k, v in vr.items()},
           "rank": int((c["excess"] > vr["excess"]).sum()) + 1,
           "null_mean_coaches_at_least_as_good": float(sims.mean()),
           "null_share_with_one_or_more": float((sims >= 1).mean()),
           "top": c.sort_values("excess", ascending=False).head(8).round(2).reset_index().to_dict("records"),
           "league_big_dog_win": float(d["w"].mean()), "league_big_dog_exp": float(d["p"].mean())}
    return res


# ---------------------------------------------------------------- 2. variance components
def tau(t: pd.DataFrame, who: str, sit: str | None, r: str, min_n: int = 8) -> dict:
    """Between-group SD of the true mean residual (method of moments) and a split-half check by season parity."""
    d = t[t[r].notna() & t[who].notna()]
    if sit:
        d = d[d["sit"] == sit]
    s2 = d[r].var()
    a = d.groupby(who)[r].agg(["mean", "size"])
    a = a[a["size"] >= min_n]
    w = a["size"] / a["size"].sum()
    between = float((w * (a["mean"] - (w * a["mean"]).sum()) ** 2).sum())
    noise = float((w * s2 / a["size"]).sum())
    tau2 = between - noise
    # split half: even seasons against odd seasons
    h = d.assign(half=d["season"] % 2).groupby([who, "half"])[r].agg(["mean", "size"]).unstack("half")
    h = h[(h[("size", 0)] >= min_n // 2) & (h[("size", 1)] >= min_n // 2)]
    rho = float(np.corrcoef(h[("mean", 0)], h[("mean", 1)])[0, 1]) if len(h) > 5 else float("nan")
    # bootstrap the split-half correlation over groups
    rr = []
    for _ in range(1000):
        i = rng.integers(0, len(h), len(h))
        rr.append(np.corrcoef(h[("mean", 0)].to_numpy()[i], h[("mean", 1)].to_numpy()[i])[0, 1])
    return {"groups": int(len(a)), "games": int(a["size"].sum()), "resid_sd": float(np.sqrt(s2)),
            "tau": float(np.sqrt(max(tau2, 0))), "tau2": tau2, "split_groups": int(len(h)), "split_r": rho,
            "split_lo": float(np.nanquantile(rr, .025)), "split_hi": float(np.nanquantile(rr, .975))}


# ---------------------------------------------------------------- 3. forward prediction
def history_features(t: pd.DataFrame, r: str, k: float) -> pd.DataFrame:
    """For each side-game, shrunk averages of that side's earlier residuals (strictly earlier games):
    {who}_all and {who}_sit for coach, team, and quarterback. Average = sum / (n + k)."""
    S, N = defaultdict(float), defaultdict(int)
    cols = {f"{w}_{s}": np.zeros(len(t)) for w in ("coach", "team", "qb") for s in ("all", "sit")}
    gi = t["gi"].to_numpy()
    vals = {w: t[w].to_numpy() for w in ("coach", "team", "qb")}
    sit, res = t["sit"].to_numpy(), t[r].to_numpy()
    i, n = 0, len(t)
    while i < n:
        j = i
        while j < n and gi[j] == gi[i]:
            j += 1
        for x in range(i, j):                  # read before either side of this game is added
            for w in ("coach", "team", "qb"):
                key = vals[w][x]
                cols[f"{w}_all"][x] = S[(w, key)] / (N[(w, key)] + k)
                cols[f"{w}_sit"][x] = S[(w, key, sit[x])] / (N[(w, key, sit[x])] + k)
        for x in range(i, j):
            if res[x] == res[x]:
                for w in ("coach", "team", "qb"):
                    key = vals[w][x]
                    if key == key:
                        S[(w, key)] += res[x]; N[(w, key)] += 1
                        S[(w, key, sit[x])] += res[x]; N[(w, key, sit[x])] += 1
        i = j
    return pd.DataFrame(cols, index=t.index)


def game_level(t: pd.DataFrame, f: pd.DataFrame, r: str) -> pd.DataFrame:
    """Home row minus away row: one row per game, target is the home residual."""
    h, a = t["home"].to_numpy(), ~t["home"].to_numpy()
    g = pd.DataFrame({"gi": t.loc[h, "gi"].to_numpy(), "season": t.loc[h, "season"].to_numpy(),
                      "y": t.loc[h, r].to_numpy(), "sit": t.loc[h, "sit"].to_numpy()})
    for c in f.columns:
        g[c] = f.loc[h, c].to_numpy() - f.loc[a, c].to_numpy()
    return g


def forward(g: pd.DataFrame, feats: list[str], first: int) -> dict:
    """Least squares (no intercept) on earlier seasons, predicting each later season. Compare squared error to zero.
    Bootstrap over games for the change in mean squared error (negative = better)."""
    g = g[g["y"].notna()]
    pred = np.full(len(g), np.nan)
    for S in range(first, LAST + 1):
        tr, te = g[g["season"] < S], (g["season"] == S).to_numpy()
        X = tr[feats].to_numpy()
        b = np.linalg.lstsq(X, tr["y"].to_numpy(), rcond=None)[0]
        pred[te] = g.loc[te, feats].to_numpy() @ b
    m = ~np.isnan(pred)
    y, p = g["y"].to_numpy()[m], pred[m]
    d = (y - p) ** 2 - y ** 2
    lo, hi = model._boot_ci(d)
    X, yy = g.loc[m, feats].to_numpy(), y
    b_all = np.linalg.lstsq(X, yy, rcond=None)[0]
    # ATS-style check: does the predicted side cover more than half the time (pushes dropped)
    nz = (p != 0) & (y != 0)
    hit = float((np.sign(p[nz]) == np.sign(y[nz])).mean())
    big = nz & (np.abs(p) >= 1)
    return {"games": int(m.sum()), "mse_zero": float((y ** 2).mean()), "mse_change": float(d.mean()),
            "lo": lo, "hi": hi, "corr": float(np.corrcoef(p, y)[0, 1]) if p.std() > 0 else 0.0,
            "slope_all": [float(x) for x in b_all], "side_hit": hit,
            "side_hit_1pt": float((np.sign(p[big]) == np.sign(y[big])).mean()) if big.any() else None,
            "n_1pt": int(big.sum())}


def logloss_check(g: pd.DataFrame, feats: list[str], t_games: pd.DataFrame, first: int) -> dict:
    """Shift the blend by the forward-fitted residual prediction and score win probabilities."""
    d = g.merge(t_games[["gi", "result", "blend", "sigma"]], on="gi")
    d = d[d["blend"].notna()]
    pred = np.full(len(d), np.nan)
    for S in range(first, LAST + 1):
        tr, te = d[d["season"] < S], (d["season"] == S).to_numpy()
        b = np.linalg.lstsq(tr[feats].to_numpy(), tr["y"].to_numpy(), rcond=None)[0]
        pred[te] = d.loc[te, feats].to_numpy() @ b
    m = ~np.isnan(pred)
    d, pred = d[m], pred[m]
    y = model.outcome(d["result"])
    a = model.log_loss(y, model.prob(d["blend"] + pred, d["sigma"]))
    b0 = model.log_loss(y, model.prob(d["blend"], d["sigma"]))
    lo, hi = model._boot_ci(np.asarray(a - b0, float))
    return {"games": int(len(d)), "before": float(b0.mean()), "after": float(a.mean()), "change": float((a - b0).mean()),
            "lo": lo, "hi": hi}


def main():
    g = load()
    t = sides(g)
    out = {"rarity": rarity(t)}
    rv = out["rarity"]
    print(f"Vrabel as a {BIG:.0f}+ point underdog: {rv['vrabel']['wins']:.0f} wins in {rv['vrabel']['n']:.0f}, "
          f"expected {rv['vrabel']['exp']:.1f}; rank {rv['rank']} of {rv['coaches_15plus']} coaches with 15+ such games")
    print(f"  with no skill anywhere, coaches at least that far above expected: {rv['null_mean_coaches_at_least_as_good']:.2f} "
          f"on average; at least one in {100 * rv['null_share_with_one_or_more']:.0f} percent of simulations")

    out["tau"] = {}
    for r, lo in (("r_line", 1999), ("r_model", 2012)):
        tt = t[t["season"] >= lo]
        for who in ("coach", "team", "qb"):
            for sit in (None, "big_dog", "big_fav"):
                key = f"{r}|{who}|{sit or 'all'}"
                out["tau"][key] = x = tau(tt, who, sit, r)
                print(f"tau {key:26s} groups {x['groups']:4d} games {x['games']:6d} sd {x['resid_sd']:5.1f} "
                      f"tau {x['tau']:4.2f}  split-half r {x['split_r']:+.2f} ({x['split_lo']:+.2f} to {x['split_hi']:+.2f}, {x['split_groups']} groups)")

    out["forward"] = {}
    sets = {"coach_all": ["coach_all"], "coach_sit": ["coach_sit"], "coach_both": ["coach_all", "coach_sit"],
            "team_both": ["team_all", "team_sit"], "qb_both": ["qb_all", "qb_sit"],
            "everything": [f"{w}_{s}" for w in ("coach", "team", "qb") for s in ("all", "sit")]}
    for r, first in (("r_line", 2005), ("r_model", 2015)):
        for k in KS:
            f = history_features(t, r, k)
            gg = game_level(t, f, r)
            for nm, fs in sets.items():
                x = forward(gg, fs, first)
                out["forward"][f"{r}|k{k}|{nm}"] = x
                print(f"fwd {r} k={k:3d} {nm:11s} n={x['games']} MSE {x['mse_zero']:.2f} change {x['mse_change']:+.3f} "
                      f"({x['lo']:+.3f} to {x['hi']:+.3f}) corr {x['corr']:+.3f} side {x['side_hit']:.3f} "
                      f"(|p|>=1: {x['side_hit_1pt'] if x['side_hit_1pt'] is None else round(x['side_hit_1pt'], 3)}, n={x['n_1pt']})")
            # big-underdog games only: the situation in the theory
            dog = gg[(gg["sit"] == "big_dog") | (gg["sit"] == "big_fav")]
            x = forward(dog, ["coach_sit"], first)
            out["forward"][f"{r}|k{k}|coach_sit_big_games"] = x
            print(f"fwd {r} k={k:3d} coach_sit, 6+ pt games only n={x['games']} change {x['mse_change']:+.3f} "
                  f"({x['lo']:+.3f} to {x['hi']:+.3f}) corr {x['corr']:+.3f}")

    # model target: does the coach history (built from model residuals, or from residuals vs the line) help log loss
    out["logloss"] = {}
    for src in ("r_model", "r_line"):
        for k in (50, 100, 200):
            f = history_features(t, src, k)
            gg = game_level(t, f, src)
            gg["y"] = t.loc[t["home"], "r_model"].to_numpy()       # target is always the model residual
            for nm in ("coach_both", "everything"):
                x = logloss_check(gg, sets[nm], g, 2015)
                out["logloss"][f"{src}|k{k}|{nm}"] = x
                print(f"logloss history {src} k={k} {nm:10s} n={x['games']} {x['before']:.4f} -> {x['after']:.4f} "
                      f"({x['change']:+.4f}, {x['lo']:+.4f} to {x['hi']:+.4f})")

    (ROOT / "artifacts/nfl/expectations.json").write_text(json.dumps(out, indent=1, default=float) + "\n")


if __name__ == "__main__":
    main()
