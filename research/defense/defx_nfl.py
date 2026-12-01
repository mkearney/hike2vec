"""Defense experiments on hike2vec's NFL season-ahead backtest (linear game model, 2012-2025).

usage: python defx_nfl.py base.pkl nflverse_dir
"""
import os
import pickle
import sys

os.environ["HIKE2VEC_LEAGUE"] = "nfl"
os.environ.setdefault("HIKE2VEC_TODAY", "2026-12-01")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # the repository
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.linear_model import RidgeCV  # noqa: E402

from hike2vec import features, model  # noqa: E402

BASE, NV = sys.argv[1:3]
B = pickle.load(open(BASE, "rb"))
G = B["G"][B["G"]["home_pts"].notna()].copy()
G["event_id"] = G["event_id"].astype(str)
G["date"] = pd.to_datetime(G["date"], utc=True)
sides = features.side_frame(G, B["snaps"], B["finals"], B["elo_pre"], B["kal_pre"], B["qbp"])
T0 = features.game_table(G, sides)
T0 = T0[T0["margin"].notna()].reset_index(drop=True)
T0["event_id"] = T0["event_id"].astype(str)


# ------------------------------------------------------------------ backtest (as model.backtest, linear only)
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
        out.append(pd.DataFrame({"season": S, "event_id": te["event_id"].to_numpy(), "wk": te["wk"].to_numpy(),
                                 "margin": te["margin"].to_numpy(), "line": te["home_line"].to_numpy(float), "pred": p}))
    bt = pd.concat(out, ignore_index=True)
    bt["sigma"] = model.DEFAULT_SIGMA
    for S in sorted(bt["season"].unique()):
        prev = bt[bt["season"] < S]
        if len(prev) > 500:
            bt.loc[bt["season"] == S, "sigma"] = model.fit_sigma(prev["pred"], prev["margin"])
    bt["ll"] = model.log_loss(model.outcome(bt["margin"]), model.prob(bt["pred"], bt["sigma"]))
    return bt, coef


BASE_BT = None


def run(name, extra=None, X=None, T=None, mask=None):
    """extra(t) -> extra columns added to lin_X; X(t) replaces lin_X entirely."""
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
    msg = (f"{name:60s} {bt['ll'].mean():.4f} {diff.mean():+.5f} [{lo:+.4f},{hi:+.4f}] better in {(per < 0).sum()}/14"
           f"  wk1-4 {diff[(bt['wk'] <= 4).to_numpy()].mean():+.4f}")
    if mask is not None:
        m = mask(bt)
        msg += f"  flagged games n={m.sum()} {diff[m].mean():+.4f}"
    k = len(model.LIN_NAMES) if not X else None
    if extra and k is not None:
        msg += f"  coef {np.round(coef[k:], 3).tolist()}"
    print(msg, flush=True)
    return bt


print(f"{len(T0)} games in the table; backtest 2012-2025", flush=True)
run("baseline (published linear model: 0.6177)")


# ================================================================== 1. team level: offense and defense apart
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
run("team: split this season's ratings only", X=lambda t: lin_split(t, split_pri=False))
# how stable is each side, season to season? (adjusted points and EPA, final vs next season's final)
F = B["finals"].copy()
nx = F.assign(season=F["season"] - 1).set_index(["season", "team"])
cur = F.set_index(["season", "team"])
j = cur.join(nx, rsuffix="_next", how="inner")
for c in ("pts_o", "pts_d", "epa_o", "epa_d"):
    print(f"  year-to-year r, {c}: {np.corrcoef(j[c], j[c + '_next'])[0, 1]:.2f}")

# ================================================================== 2. defenders: who's missing
box = B["box"].copy()
box["event_id"] = box["event_id"].astype(str)
box = box[box["event_id"].isin(set(G["event_id"]))]
dfn = box[box["cats"].str.contains("defensive|interceptions")].copy()
for c in ("tackles", "tfl", "sacks", "qb_hits", "pd", "ints"):
    dfn[c] = dfn[c].fillna(0.0)
dfn["prod"] = dfn["tackles"] + 2 * dfn["tfl"] + 4 * dfn["sacks"] + 2 * dfn["qb_hits"] + 3 * dfn["pd"] + 5 * dfn["ints"]
dfn["play"] = 2 * dfn["tfl"] + 4 * dfn["sacks"] + 2 * dfn["qb_hits"] + 3 * dfn["pd"] + 5 * dfn["ints"]

# nflverse: snaps (2013 on), injury reports (2009 on), id cross-walk
ng = pd.read_csv(f"{NV}/games.csv")
ng = ng[ng["espn"].notna()].copy()
ng["espn"] = ng["espn"].astype("int64").astype(str)
ng = ng[ng["espn"].isin(set(G["event_id"]))]
gi = G.set_index("event_id")
side_id = {}
for r in ng.itertuples():
    side_id[(r.game_id, r.home_team)] = (r.espn, gi.at[r.espn, "home_id"])
    side_id[(r.game_id, r.away_team)] = (r.espn, gi.at[r.espn, "away_id"])
pl = pd.read_csv(f"{NV}/players.csv", low_memory=False)
g2p = pl.dropna(subset=["gsis_id", "pfr_id"]).set_index("gsis_id")["pfr_id"].to_dict()
DEF_POS = {"DE": "DL", "DT": "DL", "NT": "DL", "DL": "DL", "LB": "LB", "OLB": "LB", "ILB": "LB", "MLB": "LB",
           "CB": "DB", "S": "DB", "SS": "DB", "FS": "DB", "DB": "DB"}
sn = pd.concat([pd.read_parquet(f"{NV}/snap_counts_{y}.parquet") for y in range(2013, 2026)], ignore_index=True)
sn = sn[sn["defense_snaps"] > 0].copy()
k = [side_id.get((g, t)) for g, t in zip(sn["game_id"], sn["team"])]
sn["event_id"] = [x[0] if x else None for x in k]
sn["team_id"] = [x[1] if x else None for x in k]
print(f"snap rows matched to ESPN games: {sn['event_id'].notna().mean():.3f}", flush=True)
sn = sn[sn["event_id"].notna()]
sn["grp"] = sn["position"].map(DEF_POS).fillna("DB")
inj = pd.concat([pd.read_parquet(f"{NV}/injuries_{y}.parquet") for y in range(2009, 2026)], ignore_index=True)
gk = {}
for r in ng.itertuples():
    gk[(r.season, r.week, r.home_team)] = r.game_id
    gk[(r.season, r.week, r.away_team)] = r.game_id
inj["game_id"] = [gk.get((int(s), int(w), t)) for s, w, t in zip(inj["season"], inj["week"], inj["team"])]
k = [side_id.get((g, t)) for g, t in zip(inj["game_id"], inj["team"])]
inj["event_id"] = [x[0] if x else None for x in k]
inj["team_id"] = [x[1] if x else None for x in k]
inj["pfr"] = inj["gsis_id"].map(g2p)
inj = inj[inj["event_id"].notna()]
print(f"injury rows matched to games: {len(inj)}; with a PFR id {inj['pfr'].notna().mean():.3f}", flush=True)
OUT = {(e, t): set(x) for (e, t), x in inj[inj["report_status"].isin(["Out", "Doubtful"])].groupby(["event_id", "team_id"])["pfr"]}
QST = {(e, t): set(x) for (e, t), x in inj[inj["report_status"] == "Questionable"].groupby(["event_id", "team_id"])["pfr"]}

# team schedules (date order within a season)
tgm = pd.concat([G[["event_id", "season", "date", "home_id"]].rename(columns={"home_id": "team"}),
                 G[["event_id", "season", "date", "away_id"]].rename(columns={"away_id": "team"})])
tgm = tgm.sort_values(["team", "date"])
SCHED = {k_: list(v["event_id"]) for k_, v in tgm.groupby(["team", "season"])}
DECAY = 0.5 ** (1 / 4)            # the ratings' half-life: four weeks


def missing(table, val, pid="athlete_id", absent=None, quality=None, groups=None):
    """Per team-game: sum over the team's defenders of their recent weight (decayed average of `val` over this season's
    earlier games, 0 for games missed) for those absent from this game. absent(event, team, ids) -> set of ids that are
    out (default: not in this game's table). quality: pid -> multiplier. groups: pid -> group label (one column each)."""
    tab = {k_: dict(zip(v[pid], v[val])) for k_, v in table.groupby(["event_id", "team_id"])}
    rows = []
    for (team, season), evs in SCHED.items():
        acc, wsum = {}, 0.0
        for e in evs:
            here = tab.get((e, team))
            if here is None:
                continue            # no data for this game (e.g. no snap counts)
            if wsum > 0:
                w = {p: a / wsum for p, a in acc.items()}
                out = absent(e, team, w) if absent else {p for p in w if p not in here}
                r = {"event_id": e, "team": team}
                if groups is None:
                    r["miss"] = sum(w[p] * (quality.get(p, 1.0) if quality else 1.0) for p in out if p in w)
                else:
                    for gname in ("DL", "LB", "DB"):
                        r["miss_" + gname] = sum(w[p] for p in out if p in w and groups.get(p) == gname)
                rows.append(r)
            for p in acc:
                acc[p] *= DECAY
            wsum = wsum * DECAY + 1.0
            for p, a in here.items():
                acc[p] = acc.get(p, 0.0) + a
    return pd.DataFrame(rows)


def attach(m, cols):
    t = T0.copy()
    m = m.set_index(["event_id", "team"])
    for side in ("a", "b"):
        idx = list(zip(t["event_id"], t[f"{side}_team"]))
        for c in cols:
            t[f"{side}_{c}"] = m[c].reindex(idx).fillna(0.0).to_numpy()
    return t


def dcol(cols):
    return lambda t: np.column_stack([(t["a_" + c] - t["b_" + c]).to_numpy(float) for c in cols])


def big(cols, thr):
    def f(bt):
        x = TT.set_index("event_id").reindex(bt["event_id"])
        v = np.abs(sum((x["a_" + c] - x["b_" + c]).to_numpy(float) for c in cols))
        return v >= thr
    return f


# shares of the team's defensive production in each game
for c in ("prod", "play"):
    dfn[c + "_sh"] = dfn[c] / dfn.groupby(["event_id", "team_id"])[c].transform("sum").replace(0, np.nan)
    dfn[c + "_sh"] = dfn[c + "_sh"].fillna(0.0)
dfn["one"] = 1.0
sn["pct"] = sn["defense_pct"].astype(float)

print("\n--- defenders absent from the game (hindsight on who plays, like the backtest's actual QB) ---", flush=True)
for label, table, val, pid in (("box score: share of defensive production missing", dfn, "prod_sh", "athlete_id"),
                               ("box score: share of sacks/TFL/hits/PD/INT missing", dfn, "play_sh", "athlete_id"),
                               ("box score: regulars missing (count-weighted)", dfn, "one", "athlete_id"),
                               ("snaps 2013+: defensive snap share missing (players)", sn, "pct", "pfr_player_id")):
    m = missing(table, val, pid)
    TT = attach(m, ["miss"])
    x = (TT["a_miss"] - TT["b_miss"]).abs()
    thr = float(np.quantile(x[x > 0], 0.9)) if (x > 0).any() else 1
    print(f"  {label}: mean per team-game {m['miss'].mean():.3f}, 90th pct of |diff| {thr:.3f}", flush=True)
    run(f"miss/{label}", extra=dcol(["miss"]), T=TT, mask=big(["miss"], thr))
    if label.startswith("snaps"):
        SNAP_MISS = TT

# snaps by position group
grp = sn.drop_duplicates("pfr_player_id", keep="last").set_index("pfr_player_id")["grp"].to_dict()
m = missing(sn, "pct", "pfr_player_id", groups=grp)
TT = attach(m, ["miss_DL", "miss_LB", "miss_DB"])
run("miss/snaps 2013+: by group (DL, LB, DB)", extra=dcol(["miss_DL", "miss_LB", "miss_DB"]), T=TT)

# quality: playmaking per snap, shrunk toward the position-group average, from earlier seasons and games (approximate:
# career through the previous season, so no leakage from the current game)
pl_e = pl.dropna(subset=["pfr_id", "espn_id"]).copy()
pl_e["espn_id"] = pl_e["espn_id"].astype("int64").astype(str)
p2e = pl_e.set_index("pfr_id")["espn_id"].to_dict()
sn["espn"] = sn["pfr_player_id"].map(p2e)
print(f"snap defenders with an ESPN id: {sn['espn'].notna().mean():.3f}", flush=True)
x = sn.merge(dfn[["event_id", "athlete_id", "play"]].rename(columns={"athlete_id": "espn"}), on=["event_id", "espn"], how="left")
x["play"] = x["play"].fillna(0.0)
x["full"] = x["pct"]                       # full-game equivalents
ps = x.groupby(["pfr_player_id", "season"])[["play", "full"]].sum().reset_index()
gs = x.groupby(["grp"])[["play", "full"]].sum()
rate_g = (gs["play"] / gs["full"]).to_dict()


def quality_by_season():
    """pfr -> {season: multiplier from seasons before it}"""
    q = {}
    for pid, v in ps.sort_values("season").groupby("pfr_player_id"):
        g_ = grp.get(pid, "DB")
        r0 = rate_g[g_]
        P_ = F_ = 0.0
        for s_, pp, ff in zip(v["season"], v["play"], v["full"]):
            q[(pid, s_)] = ((P_ + 8 * r0) / (F_ + 8)) / r0
            P_, F_ = 0.6 * P_ + pp, 0.6 * F_ + ff
            q[(pid, s_ + 1)] = ((P_ + 8 * r0) / (F_ + 8)) / r0
    return q


QS = quality_by_season()
rowsq = []
tabq = {k_: dict(zip(v["pfr_player_id"], v["pct"])) for k_, v in sn.groupby(["event_id", "team_id"])}
season_of = G.set_index("event_id")["season"].to_dict()
for (team, season), evs in SCHED.items():
    acc, wsum = {}, 0.0
    for e in evs:
        here = tabq.get((e, team))
        if here is None:
            continue
        if wsum > 0:
            w = {p: a / wsum for p, a in acc.items()}
            rowsq.append({"event_id": e, "team": team,
                          "miss_q": sum(w[p] * QS.get((p, season), 1.0) for p in w if p not in here)})
        for p in acc:
            acc[p] *= DECAY
        wsum = wsum * DECAY + 1.0
        for p, a in here.items():
            acc[p] = acc.get(p, 0.0) + a
mq = pd.DataFrame(rowsq)
TT = attach(mq, ["miss_q"])
run("miss/snaps 2013+: missing snaps x playmaking quality", extra=dcol(["miss_q"]), T=TT)

# ------------------------------------------------------------------ honest: the final injury report
print("\n--- defenders listed Out or Doubtful on the final injury report (what the live site could know) ---", flush=True)
inj_def = inj[inj["position"].isin(list(DEF_POS) + ["DB", "LB", "DL"])]
print(f"  defender listings per team-game: Out/Doubtful {inj_def['report_status'].isin(['Out', 'Doubtful']).sum() / max(1, inj_def[['event_id', 'team_id']].drop_duplicates().shape[0]):.2f}", flush=True)
m = missing(sn, "pct", "pfr_player_id", absent=lambda e, t, w: OUT.get((e, t), set()))
TT = attach(m, ["miss"])
run("injury report: Out/Doubtful defenders' snap share (2013+)", extra=dcol(["miss"]), T=TT)
mq2 = missing(sn, "pct", "pfr_player_id", absent=lambda e, t, w: QST.get((e, t), set()))
m = m.merge(mq2.rename(columns={"miss": "miss_qst"}), on=["event_id", "team"], how="outer").fillna(0.0)
TT = attach(m, ["miss", "miss_qst"])
run("injury report: Out/Doubtful and Questionable as two inputs", extra=dcol(["miss", "miss_qst"]), T=TT)

# ------------------------------------------------------------------ what's the effect in points, and does the line know?
res = BASE_BT.merge(SNAP_MISS[["event_id", "a_miss", "b_miss"]], on="event_id")
res = res[res["season"] >= 2014]
res["dm"] = res["a_miss"] - res["b_miss"]
X = np.column_stack([res["dm"]])
y = (res["margin"] - res["pred"]).to_numpy()
b = np.linalg.lstsq(X, y, rcond=None)[0][0]
se = np.sqrt(np.sum((y - X[:, 0] * b) ** 2) / (len(y) - 1) / np.sum(X[:, 0] ** 2))
print(f"\nresidual margin on missing-snap difference (actual absences, 2014-2025): {b:+.2f} points per player of snaps (se {se:.2f}), n={len(y)}")
L = res[res["line"].notna()]
yl = (-L["line"] - L["pred"]).to_numpy()
xl = L["dm"].to_numpy()
bl = (xl @ yl) / (xl @ xl)
sel = np.sqrt(np.sum((yl - xl * bl) ** 2) / (len(yl) - 1) / (xl @ xl))
print(f"closing line minus model on the same difference: {bl:+.2f} points per player (se {sel:.2f}), n={len(yl)}")

# ================================================================== 3. between seasons: returning defensive production
season_box = dfn.merge(G[["event_id", "season"]], on="event_id", suffixes=("", "_g"))
ps_ = season_box.groupby(["season", "team_id", "athlete_id"])["prod"].sum().reset_index()
on_team = set(zip(ps_["season"], ps_["team_id"], ps_["athlete_id"]))
any_team = set(zip(ps_["season"], ps_["athlete_id"]))
ret_rows = []
for (s_, t_), v in ps_.groupby(["season", "team_id"]):
    tot = v["prod"].sum()
    back = v[[(s_ + 1, t_, a) in on_team for a in v["athlete_id"]]]["prod"].sum()
    ret_rows.append({"season": s_ + 1, "team": t_, "ret_d": back / tot if tot else np.nan})
ret = pd.DataFrame(ret_rows)
inc = ps_.copy()
inc_rows = []
nxt = ps_.assign(season=ps_["season"] - 1)[["season", "team_id", "athlete_id"]].rename(columns={"team_id": "new_team"})
mv = ps_.merge(nxt, on=["season", "athlete_id"])
mv = mv[mv["new_team"] != mv["team_id"]]
lg_tot = ps_.groupby(["season", "team_id"])["prod"].sum().groupby("season").mean()
incoming = (mv.groupby(["season", "new_team"])["prod"].sum() / mv["season"].map(lg_tot).groupby([mv["season"], mv["new_team"]]).first())
incoming = incoming.reset_index().rename(columns={"new_team": "team", 0: "inc_d"})
incoming["season"] += 1
incoming.columns = ["season", "team", "inc_d"]
ret = ret.merge(incoming, on=["season", "team"], how="left").fillna({"inc_d": 0.0})
print(f"\nreturning share of last season's defensive production: mean {ret['ret_d'].mean():.2f}, sd {ret['ret_d'].std():.2f}; "
      f"incoming from other teams: mean {ret['inc_d'].mean():.2f}", flush=True)
TT = T0.copy()
r_ = ret.set_index(["season", "team"])
for side in ("a", "b"):
    idx = list(zip(TT["season"], TT[f"{side}_team"]))
    TT[f"{side}_ret_d"] = r_["ret_d"].reindex(idx).fillna(ret["ret_d"].mean()).to_numpy() - ret["ret_d"].mean()
    TT[f"{side}_inc_d"] = r_["inc_d"].reindex(idx).fillna(0.0).to_numpy() - ret["inc_d"].mean()


def ret_cols(t, which=("pts", "epa"), inc=False):
    g = model.g_weight(t)
    cols = []
    for s in which:
        a = t[f"a_p_{s}_d"] * t["a_ret_d"] - t[f"b_p_{s}_d"] * t["b_ret_d"]
        cols += [-a.to_numpy(float), -(g * a).to_numpy(float)]
    if inc:
        v = (t["a_inc_d"] - t["b_inc_d"]).to_numpy(float)
        cols += [v, g * v]
    return np.column_stack(cols)


run("returning: last season's defense x share of its production back", extra=lambda t: ret_cols(t), T=TT)
run("returning: same, plus incoming production from other teams", extra=lambda t: ret_cols(t, inc=True), T=TT)
