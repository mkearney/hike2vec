"""Quarterback experiments on hike2vec's NFL season-ahead backtest (linear game model, 2012-2025).

usage: python qbx.py <base.pkl> <out.jsonl> [variant ...]
"""
import json
import os
import pickle
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # the repository
WORK = os.environ.get("WORK", "work")      # scratch inputs: base.pkl, nflverse/, pre/
import time
from collections import defaultdict

os.environ["HIKE2VEC_LEAGUE"] = "nfl"
os.environ.setdefault("HIKE2VEC_TODAY", "2026-12-01")
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.linear_model import RidgeCV  # noqa: E402

from hike2vec import features, model, qb  # noqa: E402

BASE, OUT = sys.argv[1:3]
ONLY = set(sys.argv[3:])
B = pickle.load(open(BASE, "rb"))
G, qbp0, op, snaps, finals = B["G"], B["qbp"], B["op"].copy(), B["snaps"], B["finals"]
G = G[G["home_pts"].notna()].copy()
G["date"] = pd.to_datetime(G["date"], utc=True)
priors = B["priors"]

# baseline modelling table (identical to the pipeline's)
sides = features.side_frame(G, snaps, finals, B["elo_pre"], B["kal_pre"], qbp0)
T0 = features.game_table(G, sides)
T0 = T0[T0["margin"].notna()].reset_index(drop=True)

# ------------------------------------------------------------------ play-level inputs
op["date"] = op["event_id"].map(G.set_index("event_id")["date"])
op["wk"] = op["event_id"].map(T0.set_index("event_id")["wk"])
qb_ids = set(op.loc[op["kind"] == "pass", "passer_id"].dropna())
drop = op[(op["kind"] == "pass") & op["passer_id"].notna()].copy()
drop["pid"] = drop["passer_id"]
runs = op[(op["kind"] == "rush") & ~op["scramble"].astype(bool) & op["rusher_id"].isin(qb_ids)].copy()
runs["pid"] = runs["rusher_id"]
lg_pass = drop.groupby("season")["epa"].mean()
lg_run = op[op["kind"] == "rush"].groupby("season")["epa"].mean()
drop["rel"] = drop["epa"] - drop["season"].map(lg_pass)
runs["rel"] = runs["epa"] - runs["season"].map(lg_run)
# a designed QB run vs the league's average dropback would be the other natural baseline; runs are judged vs runs
# score state: margin from the offense's view before the play
for d in (drop, runs):
    off_home = d["off"] == d["home_id"]
    d["lead"] = np.where(off_home, d["hs"] - d["as"], d["as"] - d["hs"])
    d["garbage"] = ((d["q"] >= 4) & (d["lead"].abs() >= 17)) | ((d["q"] == 3) & (d["lead"].abs() >= 28))

# opponent pass defense before each game: this season's snapshot blended with last season's final
sn = snaps.set_index(["season", "wk", "team"])
fn = finals.assign(season=finals["season"] + 1).set_index(["season", "team"])["pass_d"]


def opp_def(df):
    key = list(zip(df["season"], df["wk"], df["def"]))
    cur = sn["pass_d"].reindex(key).to_numpy(float)
    gp = sn["gp"].reindex(key).to_numpy(float)
    pri = fn.reindex(list(zip(df["season"], df["def"]))).to_numpy(float)
    cur, gp, pri = np.nan_to_num(cur), np.nan_to_num(gp), np.nan_to_num(pri)
    return (gp * cur + 4 * 0.6 * pri) / (gp + 4)


drop["opp"] = opp_def(drop)
lg_db = drop.groupby("season")["rel"].size()

# preseason dropbacks (2013 on), EPA vs that preseason's average dropback: season -> [(pid, n, e)]
_pre = pd.read_parquet(WORK + "/pre/pre_dropbacks.parquet")
_pre["rel"] = _pre["epa"] - _pre.groupby("season")["epa"].transform("mean")
PRE = {s_: list(x.groupby("passer_id")["rel"].agg(["size", "sum"]).itertuples(name=None))
       for s_, x in _pre.groupby("season")}

# starters: the passer with the most dropbacks (as in qb.pregame)
st_tab = qbp0[["event_id", "team", "qb_id"]].copy()
starters = {(r.event_id, r.team): (r.qb_id if isinstance(r.qb_id, str) else None) for r in st_tab.itertuples()}
games_sorted = G.sort_values("date")


# ------------------------------------------------------------------ the value engine
def game_rows(p):
    """Per (event, player): plays (weight) and summed value above average, under the variant's rules."""
    d = drop.copy()
    e = d["rel"].to_numpy(float).copy()
    if p.get("int_w") is not None:
        m = d["interception"].to_numpy(bool)
        e[m] = p["int_w"] * e[m] + (1 - p["int_w"]) * np.nanmean(e[m])
    if p.get("fum_w") is not None:
        m = d["fumble_lost"].to_numpy(bool)
        e[m] = p["fum_w"] * e[m] + (1 - p["fum_w"]) * np.nanmean(e[m])
    if p.get("sack_w") is not None:
        m = d["sack"].to_numpy(bool)
        e[m] = p["sack_w"] * e[m] + (1 - p["sack_w"]) * np.nanmean(e[m])
    if p.get("opp_adj"):
        e = e - p["opp_adj"] * d["opp"].to_numpy(float)
    w = np.ones(len(d))
    if p.get("garbage_w") is not None:
        w = np.where(d["garbage"], p["garbage_w"], 1.0)
    d = d.assign(e=e * w, n=w)
    parts = [d[["event_id", "season", "pid", "n", "e"]]]
    if p.get("runs"):
        r = runs.copy()
        rw = p["runs"]
        parts.append(r.assign(n=rw, e=rw * r["rel"])[["event_id", "season", "pid", "n", "e"]])
    x = pd.concat(parts).groupby(["event_id", "season", "pid"], as_index=False)[["n", "e"]].sum()
    return x


class Book:
    def __init__(self, p):
        self.p = p
        self.K = p.get("K", qb.K_SHRINK)
        self.decay = p.get("decay", qb.DECAY)
        self.hl = p.get("hl")                       # in-season half-life in the player's games (None: none)
        self.games = defaultdict(list)              # pid -> [(season, n, e)]
        self.cache = {}
        self.first = {}

    def prior(self, pid):
        pr = priors.get(pid, qb.PRIOR)
        if self.p.get("prior_scale") is not None:
            pr = qb.PRIOR + self.p["prior_scale"] * (pr - qb.PRIOR)
        return self.p.get("prior_mult", 1.0) * pr + self.p.get("prior_shift", 0.0)

    def add(self, pid, season, n, e):
        self.games[pid].append((season, n, e))
        self.first.setdefault(pid, season)
        self.cache.pop(pid, None)

    def value(self, pid, season):
        if pid is None:
            return qb.PRIOR, 0.0
        c = self.cache.get(pid)
        if c and c[0] == season:
            return c[1], c[2]
        pr = self.prior(pid)
        g = self.games.get(pid)
        if not g:
            return pr, 0.0
        s = np.array([x[0] for x in g], float)
        n = np.array([x[1] for x in g], float)
        e = np.array([x[2] for x in g], float)
        keep = s <= season
        s, n, e = s[keep], n[keep], e[keep]
        w = self.decay ** (season - s)
        if self.hl:
            k = np.arange(len(s))[::-1]
            w = w * 0.5 ** (k / self.hl)
        N, E = float((w * n).sum()), float((w * e).sum())
        K = self.K
        v = (E + K * pr) / (N + K)
        self.cache[pid] = (season, v, N)
        return v, N


QUERIES = {}
QOUT = []


def pregame(p, rows_=None):
    rows_ = game_rows(p) if rows_ is None else rows_
    by_game = {k: v for k, v in rows_.groupby("event_id")}
    book = Book(p)
    hist = defaultdict(list)
    base_n = p.get("base_games", qb.BASELINE_GAMES)
    base_d = p.get("base_decay", qb.BASE_DECAY)
    out = []
    seasons_played = defaultdict(set)
    cur_season = None
    dropped = set()
    for r in games_sorted.itertuples():
        if r.season != cur_season:
            cur_season = r.season
            if p.get("pre_w"):
                for x in PRE.get(r.season, ()):
                    book.add(x[0], r.season, p["pre_w"] * x[1], p["pre_w"] * x[2])
        if p.get("pre_w") and p.get("pre_until") and r.stype == 2 and r.week > p["pre_until"] and cur_season not in dropped:
            dropped.add(cur_season)
            for x in PRE.get(r.season, ()):
                book.add(x[0], r.season, -p["pre_w"] * x[1], -p["pre_w"] * x[2])
        for team in (r.home_id, r.away_id):
            pid = starters.get((r.event_id, team))
            v, n = book.value(pid, r.season)
            h = hist[team][-base_n:]
            if h:
                w = np.array([base_d ** (len(h) - 1 - i) for i in range(len(h))])
                base = float((w * np.array([book.value(x, r.season)[0] for x in h])).sum() / w.sum())
            else:
                base = v
            exp = len([s for s in seasons_played.get(pid, ()) if s < r.season]) if pid else 0
            last = last_starter(hist[team])
            vl, _ = book.value(last, r.season)
            for qpid in QUERIES.get((r.event_id, team), ()):
                qv, _ = book.value(qpid, r.season)
                QOUT.append((r.event_id, team, qpid, qv, qv - base))
            out.append((r.event_id, team, pid, v, n, v - base if pid else 0.0, exp, last, vl,
                        vl - base if last else 0.0, book.prior(pid) if pid else qb.PRIOR))
        for x in by_game.get(r.event_id, pd.DataFrame()).itertuples():
            book.add(x.pid, r.season, x.n, x.e)
            if x.n >= 10:
                seasons_played[x.pid].add(r.season)
        for team in (r.home_id, r.away_id):
            pid = starters.get((r.event_id, team))
            if pid:
                hist[team].append(pid)
    return pd.DataFrame(out, columns=["event_id", "team", "qb_id", "qb_val", "qb_n", "qb_delta", "qb_exp", "last_qb",
                                     "qb_val_last", "qb_delta_last", "qb_prior"]), rows_


def last_starter(h):
    return h[-1] if h else None


# ------------------------------------------------------------------ backtest
def attach(T, q, cols):
    q = q.set_index(["event_id", "team"])
    for side in ("a", "b"):
        idx = list(zip(T["event_id"], T[f"{side}_team"]))
        for c in cols:
            T[f"{side}_{c}"] = q[c].reindex(idx).to_numpy()
    return T


def d(t, c):
    return (t["a_" + c] - t["b_" + c]).to_numpy(float)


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
        iq = model.LIN_NAMES.index("d_qb_val")
        out.append(pd.DataFrame({"season": S, "event_id": te["event_id"].to_numpy(), "c_val": coef[iq], "c_delta": coef[iq + 1],
                                 "wk": te["wk"].to_numpy(), "margin": te["margin"].to_numpy(),
                                 "line": te["home_line"].to_numpy(float), "pred": p,
                                 "qbchg": te["qbchg"].to_numpy()}))
    bt = pd.concat(out, ignore_index=True)
    bt["sigma"] = model.DEFAULT_SIGMA
    for S in sorted(bt["season"].unique()):
        prev = bt[bt["season"] < S]
        if len(prev) > 500:
            bt.loc[bt["season"] == S, "sigma"] = model.fit_sigma(prev["pred"], prev["margin"])
    bt["ll"] = model.log_loss(model.outcome(bt["margin"]), model.prob(bt["pred"], bt["sigma"]))
    return bt, coef


base_bt = None
log = open(OUT, "a")


def run(name, q=None, extra=None, T=None):
    """q: per team-game qb_val/qb_delta to swap in (None: baseline). extra(t) -> extra design columns."""
    global base_bt
    t = (T if T is not None else T0).copy()
    if q is not None:
        t = attach(t, q, [c for c in ("qb_val", "qb_delta", "qb_exp", "qb_n") if c in q])
    t["qbchg"] = qchg

    def fn(x):
        X = model.lin_X(x)
        return np.column_stack([X] + ([extra(x)] if extra else []))
    bt, coef = backtest(t, fn)
    if base_bt is None:
        base_bt = bt
    diff = (bt["ll"] - base_bt["ll"]).to_numpy()
    lo, hi = model._boot_ci(diff)
    ch = bt["qbchg"].to_numpy(bool)
    early = (bt["wk"] <= 4).to_numpy()
    r = {"name": name, "ll": float(bt["ll"].mean()), "delta": float(diff.mean()), "lo": lo, "hi": hi,
         "d_qbchange": float(diff[ch].mean()), "n_qbchange": int(ch.sum()), "d_wk1_4": float(diff[early].mean()),
         "coef_qb": [round(float(c), 2) for c in coef[model.LIN_NAMES.index("d_qb_val"):model.LIN_NAMES.index("d_qb_val") + 2]],
         "coef_extra": [round(float(c), 3) for c in coef[len(model.LIN_NAMES):]]}
    print(f"{name:58s} {r['ll']:.4f} {r['delta']:+.4f} [{lo:+.4f},{hi:+.4f}]  qb-change games {r['d_qbchange']:+.4f} "
          f"(n={r['n_qbchange']})  wk1-4 {r['d_wk1_4']:+.4f}  qb coef {r['coef_qb']} extra {r['coef_extra']}", flush=True)
    log.write(json.dumps(r) + "\n")
    log.flush()
    return bt


# games where either side's starter differs from its previous starter
t0 = time.time()
q_base, _ = pregame({})
chg = q_base.assign(c=(q_base["qb_id"] != q_base["last_qb"]) & q_base["last_qb"].notna())
chg = chg.set_index(["event_id", "team"])["c"]
qchg = (pd.Series(list(zip(T0["event_id"], T0["a_team"]))).map(chg).fillna(False).to_numpy(bool)
        | pd.Series(list(zip(T0["event_id"], T0["b_team"]))).map(chg).fillna(False).to_numpy(bool))
print(f"engine check: max |qb_val - pipeline| = "
      f"{(q_base.set_index(['event_id','team'])['qb_val'] - qbp0.set_index(['event_id','team'])['qb_val']).abs().max():.2e}"
      f"  ({time.time() - t0:.0f}s)  games with a QB change: {qchg.sum()} of {len(T0)}", flush=True)


# ================================================================== experiments
def want(tag):
    return not ONLY or tag in ONLY


run("baseline: current QB model")

if want("ceiling"):
    # who: the previous game's starter instead of the one who actually started
    run("ceiling/who: last game's starter (naive)", q_base.assign(qb_val=q_base["qb_val_last"], qb_delta=q_base["qb_delta_last"]))
    run("ceiling/who: no QB change info (delta = 0)", q_base.assign(qb_delta=0.0))
    # how good: the starter's value using the rest of his season too (hindsight, excluding this game)
    rows0 = game_rows({})
    tot = rows0.groupby(["pid", "season"])[["n", "e"]].sum()
    rows0 = rows0.merge(games_sorted[["event_id", "date"]], on="event_id").sort_values("date")
    rows0[["cn", "ce"]] = rows0.groupby(["pid", "season"])[["n", "e"]].cumsum()
    after = rows0.set_index(["event_id", "pid"])
    qh = q_base.copy()
    K = qb.K_SHRINK
    key = list(zip(qh["qb_id"], qh["season"])) if "season" in qh else None
    qh = qh.merge(G[["event_id", "season"]], on="event_id")
    tn = tot["n"].reindex(list(zip(qh["qb_id"], qh["season"]))).to_numpy(float)
    te_ = tot["e"].reindex(list(zip(qh["qb_id"], qh["season"]))).to_numpy(float)
    cn = after["cn"].reindex(list(zip(qh["event_id"], qh["qb_id"]))).to_numpy(float)
    ce = after["ce"].reindex(list(zip(qh["event_id"], qh["qb_id"]))).to_numpy(float)
    fn_, fe_ = np.nan_to_num(tn - cn), np.nan_to_num(te_ - ce)
    E = qh["qb_val"] * (qh["qb_n"] + K) - K * qh["qb_prior"]
    vh = (E + fe_ + K * qh["qb_prior"]) / (qh["qb_n"] + fn_ + K)
    vh = np.where(qh["qb_id"].notna(), vh, qh["qb_val"])
    base_ = qh["qb_val"] - qh["qb_delta"]
    bt_h = run("ceiling/how good: value includes rest of season (hindsight)",
               qh.assign(qb_val=vh, qb_delta=np.where(qh["qb_id"].notna(), vh - base_, 0.0)))
    # where the hindsight gain sits: by the less-known starter's track record (effective dropbacks before the game)
    tn_ = attach(T0.copy(), q_base, ["qb_n", "qb_exp"])
    tn_ = tn_[(tn_["season"] >= 2012) & (tn_["season"] <= 2025)].reset_index(drop=True)
    gain = (bt_h["ll"] - base_bt["ll"]).to_numpy()
    nmin = np.minimum(tn_["a_qb_n"], tn_["b_qb_n"]).to_numpy()
    cut = pd.cut(nmin, [-1, 50, 300, 800, 1e9], labels=["<50 db", "50-300", "300-800", "800+"])
    print(pd.DataFrame({"bucket": cut, "gain": gain, "qbchg": bt_h["qbchg"]}).groupby("bucket", observed=True)
          .agg(games=("gain", "size"), mean_gain=("gain", "mean"), total=("gain", "sum"), qb_change=("qbchg", "mean")).round(4))

VARIANTS = {
    "runs": {"runs": 1.0},
    "int50": {"int_w": 0.5},
    "int25": {"int_w": 0.25},
    "fum50": {"fum_w": 0.5},
    "sack50": {"sack_w": 0.5},
    "opp": {"opp_adj": 1.0},
    "garbage": {"garbage_w": 0.5},
    "hl16": {"hl": 16},
    "hl32": {"hl": 32},
    "decay05": {"decay": 0.5},
    "decay07": {"decay": 0.7},
    "K150": {"K": 150},
    "K400": {"K": 400},
    "prior15": {"prior_scale": 1.5},
    "base4": {"base_games": 4},
    "base12": {"base_games": 12, "base_decay": 0.85},
}
for tag, p in VARIANTS.items():
    if want(tag) or want("all"):
        q, _ = pregame(p)
        run(f"value/{tag}: {p}", q)

if want("exp") or want("all"):
    run("experience: rookie and second-year flags", q_base,
        extra=lambda t: np.column_stack([d(t.assign(a_r=(t["a_qb_exp"] == 0) * 1.0, b_r=(t["b_qb_exp"] == 0) * 1.0), "r"),
                                         d(t.assign(a_s=(t["a_qb_exp"] == 1) * 1.0, b_s=(t["b_qb_exp"] == 1) * 1.0), "s")]))


def pass_def(t, side):
    g = np.clip(t[f"{side}_gp"].to_numpy(float) / 8, 0, 1)
    return g * t[f"{side}_pass_d"].to_numpy(float) + (1 - g) * 0.6 * t[f"{side}_p_pass_d"].to_numpy(float)


def pass_off(t, side):
    g = np.clip(t[f"{side}_gp"].to_numpy(float) / 8, 0, 1)
    return g * t[f"{side}_pass_o"].to_numpy(float) + (1 - g) * 0.6 * t[f"{side}_p_pass_o"].to_numpy(float)


if want("matchup") or want("all"):
    run("matchup: QB value x opponent pass defense", q_base,
        extra=lambda t: (t["a_qb_val"] * pass_def(t, "b") - t["b_qb_val"] * pass_def(t, "a")).to_numpy(float)[:, None])
    run("matchup: QB change x team pass offense", q_base,
        extra=lambda t: (t["a_qb_delta"] * pass_off(t, "a") - t["b_qb_delta"] * pass_off(t, "b")).to_numpy(float)[:, None])


if want("qbr") or want("all"):
    import glob
    PL = pd.concat([pd.read_parquet(f, columns=["event_id", "athlete_id", "qbr", "pass_att", "sacked", "rush_att"])
                    for f in sorted(glob.glob(ROOT + "/data/nfl/processed/players_*.parquet"))])
    PL = PL[PL["qbr"].notna() & (PL["pass_att"].fillna(0) + PL["sacked"].fillna(0) > 0)]
    PL["event_id"] = PL["event_id"].astype(str)
    PL = PL.merge(G[["event_id", "season"]], on="event_id")
    PL["n"] = PL["pass_att"].fillna(0) + PL["sacked"].fillna(0) + PL["rush_att"].fillna(0)
    lgq = PL.groupby("season").apply(lambda x: np.average(x["qbr"], weights=x["n"]))
    PL["rel"] = PL["qbr"] - PL["season"].map(lgq)
    qr = PL.rename(columns={"athlete_id": "pid"}).assign(e=lambda x: x["n"] * x["rel"])[["event_id", "season", "pid", "n", "e"]]
    # scale between the two: player-season QBR vs EPA per dropback (for priors and a common unit)
    ps_e = game_rows({}).groupby(["pid", "season"])[["n", "e"]].sum()
    ps_q = qr.groupby(["pid", "season"])[["n", "e"]].sum()
    j = ps_e.join(ps_q, rsuffix="_q", how="inner")
    j = j[(j["n"] >= 200) & (j["n_q"] >= 200)]
    x, y = j["e"] / j["n"], j["e_q"] / j["n_q"]
    b = float((x * y).sum() / (x * x).sum())
    print(f"QBR points per 1.0 EPA/dropback: {b:.1f}; season-level r = {np.corrcoef(x, y)[0, 1]:.2f}", flush=True)
    for K in (250,):
        qq, _ = pregame({"prior_mult": b, "K": K}, qr)
        qq["qbr_val"], qq["qbr_delta"] = qq["qb_val"] / b, qq["qb_delta"] / b
        both = q_base.merge(qq[["event_id", "team", "qbr_val", "qbr_delta"]], on=["event_id", "team"])
        run(f"QBR: value from QBR alone (K={K})", both.assign(qb_val=both["qbr_val"], qb_delta=both["qbr_delta"]))
        for wq in (0.5, 0.7):
            run(f"QBR: value = {1 - wq:.1f} EPA + {wq:.1f} QBR (K={K})",
                both.assign(qb_val=(1 - wq) * both["qb_val"] + wq * both["qbr_val"],
                            qb_delta=(1 - wq) * both["qb_delta"] + wq * both["qbr_delta"]))
        tq = attach(T0.copy(), both, ["qbr_val", "qbr_delta"])
        run(f"QBR: EPA value + QBR value as extra inputs (K={K})", None,
            extra=lambda t: np.column_stack([d(t, "qbr_val"), d(t, "qbr_delta")]), T=tq)


if want("pre") or want("all"):
    for w in (0.25, 0.5, 1.0):
        q, _ = pregame({"pre_w": w})
        run(f"preseason dropbacks at weight {w}", q)


if want("pre2") or want("all"):
    for w, until in ((1.0, 4), (0.5, 4), (1.0, 2)):
        q, _ = pregame({"pre_w": w, "pre_until": until})
        run(f"preseason dropbacks at weight {w}, through week {until}", q)

if want("combo") or want("all"):
    import glob
    PL = pd.concat([pd.read_parquet(f, columns=["event_id", "athlete_id", "qbr", "pass_att", "sacked", "rush_att"])
                    for f in sorted(glob.glob(ROOT + "/data/nfl/processed/players_*.parquet"))])
    PL = PL[PL["qbr"].notna() & (PL["pass_att"].fillna(0) + PL["sacked"].fillna(0) > 0)]
    PL["event_id"] = PL["event_id"].astype(str)
    PL = PL.merge(G[["event_id", "season"]], on="event_id")
    PL["n"] = PL["pass_att"].fillna(0) + PL["sacked"].fillna(0) + PL["rush_att"].fillna(0)
    lgq = PL.groupby("season").apply(lambda x: np.average(x["qbr"], weights=x["n"]))
    PL["rel"] = PL["qbr"] - PL["season"].map(lgq)
    qr = PL.rename(columns={"athlete_id": "pid"}).assign(e=lambda x: x["n"] * x["rel"])[["event_id", "season", "pid", "n", "e"]]
    b = 75.7
    combos = {
        "runs + base12": ({"runs": 1.0, "base_games": 12, "base_decay": 0.85}, {"base_games": 12, "base_decay": 0.85}, 0.0),
        "runs + base12 + QBR 0.5": ({"runs": 1.0, "base_games": 12, "base_decay": 0.85}, {"base_games": 12, "base_decay": 0.85}, 0.5),
        "runs + QBR 0.5": ({"runs": 1.0}, {}, 0.5),
        "runs + QBR 0.5 + garbage": ({"runs": 1.0, "garbage_w": 0.5}, {}, 0.5),
        "runs + QBR 0.5 + pre wk1-4": ({"runs": 1.0, "pre_w": 1.0, "pre_until": 4}, {}, 0.5),
        "runs + base12 + QBR 0.5 + pre wk1-4": ({"runs": 1.0, "base_games": 12, "base_decay": 0.85, "pre_w": 1.0, "pre_until": 4},
                                                {"base_games": 12, "base_decay": 0.85}, 0.5),
    }
    for name, (pe, pq, wq) in combos.items():
        qe, _ = pregame(pe)
        if wq:
            qq, _ = pregame({"prior_mult": b, **pq}, qr)
            qe = qe.merge(qq[["event_id", "team", "qb_val", "qb_delta"]].rename(columns={"qb_val": "qv", "qb_delta": "qd"}),
                          on=["event_id", "team"])
            qe["qb_val"] = (1 - wq) * qe["qb_val"] + wq * qe["qv"] / b
            qe["qb_delta"] = (1 - wq) * qe["qb_delta"] + wq * qe["qd"] / b
        run(f"combo: {name}", qe)
