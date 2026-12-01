"""Defense experiments on hike2vec's college season-ahead backtest (linear game model, 2012-2025).
usage: python defx_cfb.py base.pkl"""
import glob
import os
import pickle
import sys

os.environ["HIKE2VEC_LEAGUE"] = "cfb"
os.environ.setdefault("HIKE2VEC_TODAY", "2026-12-01")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # the repository
sys.path.insert(0, ROOT)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.linear_model import RidgeCV  # noqa: E402

from hike2vec import features, model  # noqa: E402

B = pickle.load(open(sys.argv[1], "rb"))
G = B["G"][B["G"]["home_pts"].notna()].copy()
G["event_id"] = G["event_id"].astype(str)
sides = features.side_frame(G, B["snaps"], B["finals"], B["elo_pre"], B["kal_pre"], B["qbp"])
T0 = features.game_table(G, sides)
T0 = T0[T0["margin"].notna()].reset_index(drop=True)


def fit_predict(Xtr, ytr, wtr, Xte):
    sd = Xtr.std(0) + 1e-9
    m = RidgeCV(alphas=np.logspace(-1, 4, 21), fit_intercept=False).fit(Xtr / sd, ytr, sample_weight=wtr)
    return Xte @ (m.coef_ / sd), m.coef_ / sd


def backtest(T, fn):
    out = []
    for S in range(2012, 2026):
        tr = T[(T["season"] >= 2009) & (T["season"] < S)]
        te = T[T["season"] == S]
        p, coef = fit_predict(fn(tr), tr["margin"].to_numpy(float), model.recency(tr), fn(te))
        out.append(pd.DataFrame({"season": S, "wk": te["wk"].to_numpy(), "margin": te["margin"].to_numpy(), "pred": p}))
    bt = pd.concat(out, ignore_index=True)
    bt["sigma"] = model.DEFAULT_SIGMA
    for S in sorted(bt["season"].unique()):
        prev = bt[bt["season"] < S]
        if len(prev) > 500:
            bt.loc[bt["season"] == S, "sigma"] = model.fit_sigma(prev["pred"], prev["margin"])
    bt["ll"] = model.log_loss(model.outcome(bt["margin"]), model.prob(bt["pred"], bt["sigma"]))
    return bt, coef


BASE_BT = None


def run(name, extra=None, X=None, T=None):
    global BASE_BT
    t = T0 if T is None else T

    def fn(x):
        M = X(x) if X else model.lin_X(x)
        return np.column_stack([M] + ([extra(x)] if extra else []))
    bt, coef = backtest(t, fn)
    if BASE_BT is None:
        BASE_BT = bt
    diff = (bt["ll"] - BASE_BT["ll"]).to_numpy()
    lo, hi = model._boot_ci(diff)
    per = pd.Series(diff).groupby(bt["season"].to_numpy()).mean()
    msg = (f"{name:62s} {bt['ll'].mean():.4f} {diff.mean():+.5f} [{lo:+.4f},{hi:+.4f}] better in {(per < 0).sum()}/14"
           f"  wk1-4 {diff[(bt['wk'] <= 4).to_numpy()].mean():+.4f}")
    if extra and not X:
        msg += f"  coef {np.round(coef[len(model.LIN_NAMES):], 3).tolist()}"
    print(msg, flush=True)


print(f"{len(T0)} games", flush=True)
run("baseline (published linear model: 0.4975)")


def lin_split(t, split_cur=True, split_pri=True):
    g = model.g_weight(t)
    d = lambda c: (t["a_" + c] - t["b_" + c]).to_numpy(float)  # noqa: E731
    cols = []
    for p, split in (("", split_cur), ("p_", split_pri)):
        for s in model.LIN_STATS:
            if split:
                o, dd = d(f"{p}{s}_o"), -d(f"{p}{s}_d")
                cols += [o, g * o, dd, g * dd]
            else:
                v = d(f"{p}{s}_o") - d(f"{p}{s}_d")
                cols += [v, g * v]
    cols += [d("elo") / 25, d("kal"), d("qb_val"), d("qb_delta"), d("rest"), d("travel"),
             t["home"].to_numpy(float), (t["home"] * t["playoff"]).to_numpy(float)]
    return np.column_stack(cols).astype(float)


run("team: offense and defense ratings as separate inputs", X=lambda t: lin_split(t))
run("team: split last season's ratings only", X=lambda t: lin_split(t, split_cur=False))
F = B["finals"].copy()
j = F.set_index(["season", "team"]).join(F.assign(season=F["season"] - 1).set_index(["season", "team"]), rsuffix="_n", how="inner")
for c in ("pts_o", "pts_d", "epa_o", "epa_d"):
    print(f"  year-to-year r, {c}: {np.corrcoef(j[c], j[c + '_n'])[0, 1]:.2f}")

# ------------------------------------------------------------------ returning production
DF = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(os.path.join(ROOT, "history/cfb/defense/*.parquet")))])
DF["team_id"] = DF["team_id"].astype(str)
DF["athlete_id"] = DF["athlete_id"].astype(str)
for c in ("tackles", "tfl", "sacks", "pd", "ints", "ff"):
    DF[c] = DF[c].fillna(0.0)
DF["prod"] = DF["tackles"] + 2 * DF["tfl"] + 4 * DF["sacks"] + 3 * DF["pd"] + 5 * DF["ints"] + 3 * DF["ff"]
DF["play"] = 2 * DF["tfl"] + 4 * DF["sacks"] + 3 * DF["pd"] + 5 * DF["ints"] + 3 * DF["ff"]

box = B["box"].copy()
box["team_id"] = box["team_id"].astype(str)
box["athlete_id"] = box["athlete_id"].astype(str)
for c in ("pass_yds", "rush_yds", "rec_yds"):
    box[c] = box[c].fillna(0.0)
OF = box.groupby(["season", "team_id", "athlete_id"])[["pass_yds", "rush_yds", "rec_yds"]].sum().reset_index()
OF["prod"] = OF["pass_yds"] + OF["rush_yds"] + OF["rec_yds"]
OF["noqb"] = OF["rush_yds"] + OF["rec_yds"]


def returning(tab, col, label):
    """Share of last season's production (col) by players on the same team this season (hindsight proxy for the
    roster: the player shows up in this season's stats for that team), plus incoming production from other teams
    relative to an average team's total."""
    tab = tab[tab[col] > 0]
    on = set(zip(tab["season"], tab["team_id"], tab["athlete_id"]))
    teams_s = set(zip(tab["season"], tab["team_id"]))
    tot = tab.groupby(["season", "team_id"])[col].sum()
    rows = []
    for (s_, t_), v in tab.groupby(["season", "team_id"]):
        if (s_ + 1, t_) not in teams_s or v[col].sum() <= 0:
            continue
        back = v[[(s_ + 1, t_, a) in on for a in v["athlete_id"]]][col].sum()
        rows.append({"season": s_ + 1, "team": t_, "ret": back / v[col].sum()})
    r = pd.DataFrame(rows)
    nxt = tab[["season", "team_id", "athlete_id"]].assign(season=tab["season"] - 1).rename(columns={"team_id": "new"})
    mv = tab.merge(nxt, on=["season", "athlete_id"])
    mv = mv[mv["new"] != mv["team_id"]]
    lg = tot.groupby("season").mean()
    inc = mv.groupby(["season", "new"])[col].sum().reset_index()
    inc["inc"] = inc[col] / inc["season"].map(lg)
    inc = inc.assign(season=inc["season"] + 1).rename(columns={"new": "team"})[["season", "team", "inc"]]
    r = r.merge(inc, on=["season", "team"], how="left").fillna({"inc": 0.0})
    print(f"  {label}: {len(r)} team-seasons, returning mean {r['ret'].mean():.2f} sd {r['ret'].std():.2f}, "
          f"incoming mean {r['inc'].mean():.2f}", flush=True)
    return r


def attach(T, r, name):
    T = T.copy()
    ri = r.set_index(["season", "team"])
    for side in ("a", "b"):
        idx = list(zip(T["season"], T[f"{side}_team"].astype(str)))
        T[f"{side}_{name}_ret"] = ri["ret"].reindex(idx).fillna(r["ret"].mean()).to_numpy() - r["ret"].mean()
        T[f"{side}_{name}_inc"] = ri["inc"].reindex(idx).fillna(r["inc"].mean()).to_numpy() - r["inc"].mean()
    return T


def ret_cols(name, side_key, inc=False, direct=False):
    """side_key 'd': last season's defense ratings x returning share; 'o': offense."""
    def f(t):
        g = model.g_weight(t)
        cols = []
        sgn = -1.0 if side_key == "d" else 1.0
        for s in ("pts", "epa"):
            a = t[f"a_p_{s}_{side_key}"] * t[f"a_{name}_ret"] - t[f"b_p_{s}_{side_key}"] * t[f"b_{name}_ret"]
            cols += [sgn * a.to_numpy(float), sgn * (g * a).to_numpy(float)]
        if direct:
            v = (t[f"a_{name}_ret"] - t[f"b_{name}_ret"]).to_numpy(float)
            cols += [v, g * v]
        if inc:
            v = (t[f"a_{name}_inc"] - t[f"b_{name}_inc"]).to_numpy(float)
            cols += [v, g * v]
        return np.column_stack(cols)
    return f


print("\n--- returning production (from ESPN's season defensive stats, 2008 on) ---", flush=True)
rd = returning(DF, "prod", "defense, all production")
rp = returning(DF, "play", "defense, sacks/TFL/PD/INT/FF")
ro = returning(OF, "prod", "offense, all yards")
TT = attach(attach(attach(T0, rd, "d"), rp, "dp"), ro, "o")
run("returning D: last season's defense x share back", extra=ret_cols("d", "d"), T=TT)
run("returning D: + share back as its own input", extra=ret_cols("d", "d", direct=True), T=TT)
run("returning D: + incoming transfers", extra=ret_cols("d", "d", direct=True, inc=True), T=TT)
run("returning D (playmaking only): x share back + direct", extra=ret_cols("dp", "d", direct=True), T=TT)
run("returning O (comparison): last season's offense x share back + direct", extra=ret_cols("o", "o", direct=True), T=TT)
both = lambda t: np.column_stack([ret_cols("d", "d", direct=True)(t), ret_cols("o", "o", direct=True)(t)])  # noqa: E731
run("returning O and D together", extra=both, T=TT)
