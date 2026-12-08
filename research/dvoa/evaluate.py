"""Season-ahead backtests of the DVOA-style ratings: alone, and as inputs to the linear game model.
usage: python research/dvoa/evaluate.py base.pkl dv.pkl bt_base.pkl  (baseline.py makes bt_base.pkl)  (baseline.py makes bt_base.pkl)"""
import os, sys, pickle, json
os.environ.setdefault("HIKE2VEC_TODAY", "2026-12-08")
os.environ["HIKE2VEC_LEAGUE"] = "nfl"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
import numpy as np
import pandas as pd
from hike2vec import model
from hike2vec.config import FIRST_TRAIN_SEASON

base = pickle.load(open(sys.argv[1], "rb"))
dv = pickle.load(open(sys.argv[2], "rb"))
bt0 = pd.read_pickle(sys.argv[3])
OUT = os.path.dirname(os.path.abspath(sys.argv[3]))  # results.json and bt_dvoa.pkl go next to the baseline
T = base["T"]
STATS = ["dv", "dv_nosit", "dv_raw", "dv_pass", "dv_rush", "st", "dv8", "dvall"]


def attach(T, snaps, finals, stats):
    cur = [f"{s}_{k}" for s in stats for k in "od"]
    sn = snaps[["season", "wk", "team"] + cur]
    f = finals[["season", "team"] + cur].copy()
    f["season"] += 1
    f = f.rename(columns={c: "p_" + c for c in cur})
    for side in ("a", "b"):
        x = sn.rename(columns={c: f"{side}_{c}" for c in cur} | {"team": f"{side}_team"})
        T = T.merge(x, on=["season", "wk", f"{side}_team"], how="left")
        x = f.rename(columns={"p_" + c: f"{side}_p_{c}" for c in cur} | {"team": f"{side}_team"})
        T = T.merge(x, on=["season", f"{side}_team"], how="left")
    for c in T.columns:
        if any(c.endswith(s) for s in [f"{s}_o" for s in stats] + [f"{s}_d" for s in stats]):
            T[c] = T[c].fillna(0.0)
    return T


T = attach(T, dv["snaps"], dv["finals"], STATS)


def net(t, p, s):
    return (t[f"a_{p}{s}_o"] - t[f"a_{p}{s}_d"]) - (t[f"b_{p}{s}_o"] - t[f"b_{p}{s}_d"])


def blocks(t, stats):
    g = model.g_weight(t)
    cols = []
    for s in stats:
        for p in ("", "p_"):
            v = net(t, p, s).to_numpy(float)
            cols += [v, g * v]
    return cols


class LinX(model.Linear):
    extra: list = []
    drop: list = []   # existing stats ("epa", "pts") to zero out

    def _X(self, t):
        if self.drop:
            t = t.copy()
            for s in self.drop:
                for c in [f"{x}_{p}{s}_{k}" for x in "ab" for p in ("", "p_") for k in "od"]:
                    t[c] = 0.0
        X = super()._X(t)
        if self.extra:
            X = np.column_stack([X] + blocks(t, self.extra))
        return X


def run_linear(T, extra, drop=()):
    done = T[T["margin"].notna()]
    out = []
    for S in range(2012, 2026):
        tr = done[(done["season"] >= FIRST_TRAIN_SEASON) & (done["season"] < S)]
        te = done[done["season"] == S]
        m = LinX()
        m.extra, m.drop = list(extra), list(drop)
        m.fit(tr)
        out.append(pd.DataFrame({"event_id": te["event_id"].to_numpy(), "lin_new": m.predict(te)}))
    p = pd.concat(out)
    bt = bt0.drop(columns=["blend", "w_net", "sigma"]).merge(p, on="event_id")
    bt["linear"] = bt["lin_new"]
    bt, _ = model.add_blend(bt)
    return bt


def ll(bt, k="blend", sig=None):
    y = model.outcome(bt["margin"])
    return model.log_loss(y, model.prob(bt[k], bt["sigma"] if sig is None else sig))


def compare(bt, ref):
    m = bt.merge(ref[["event_id", "blend", "sigma"]], on="event_id", suffixes=("", "_ref"))
    y = model.outcome(m["margin"])
    a = model.log_loss(y, model.prob(m["blend"], m["sigma"]))
    b = model.log_loss(y, model.prob(m["blend_ref"], m["sigma_ref"]))
    d = a - b
    by = pd.Series(d).groupby(m["season"].to_numpy()).mean()
    rng = np.random.default_rng(0)
    seas = m["season"].to_numpy()
    groups = {s: np.where(seas == s)[0] for s in np.unique(seas)}
    keys = list(groups)
    boots = []
    for _ in range(2000):
        pick = rng.choice(keys, len(keys))
        idx = np.concatenate([groups[k] for k in pick])
        boots.append(d[idx].mean())
    lines = m["home_line"].notna().to_numpy()
    wk = m["wk"].to_numpy()
    return {"delta": float(d.mean()), "lo": float(np.quantile(boots, 0.025)), "hi": float(np.quantile(boots, 0.975)),
            "better": int((by < 0).sum()), "seasons": int(len(by)), "blend": float(a.mean()), "ref": float(b.mean()),
            "lines_delta": float(d[lines].mean()), "wk1_4": float(d[wk <= 4].mean()), "wk5_13": float(d[(wk > 4) & (wk <= 13)].mean()),
            "wk14p": float(d[wk > 13].mean()), "n": int(len(d)), "by_season": {int(k): round(float(v), 4) for k, v in by.items()}}


res = {}
ref = bt0
variants = {
    "dvoa": (["dv"], []),
    "dvoa_pass_rush": (["dv_pass", "dv_rush"], []),
    "dvoa_no_situation": (["dv_nosit"], []),
    "dvoa_real_fumbles": (["dv_raw"], []),
    "dvoa_instead_of_epa": (["dv"], ["epa"]),
    "no_epa": ([], ["epa"]),
    "dvoa_plus_st": (["dv", "st"], []),
    "st": (["st"], []),
    "dvoa_halflife8": (["dv8"], []),
    "dvoa_no_decay": (["dvall"], []),
}
for name, (ex, dr) in variants.items():
    bt = run_linear(T, ex, dr)
    res[name] = compare(bt, ref)
    print(name, {k: round(v, 4) if isinstance(v, float) else v for k, v in res[name].items() if k != "by_season"}, flush=True)
    if name == "dvoa":
        bt.to_pickle(os.path.join(OUT, "bt_dvoa.pkl"))

# ---------------- standalone: one rating, this season and last, scaled by games played, plus home field
def rating_X(t, s):
    g = model.g_weight(t)
    if s in ("elo", "kal"):
        v = (t["a_" + s] - t["b_" + s]).to_numpy(float) / (25 if s == "elo" else 1)
        return np.column_stack([v, t["home"]])
    if s == "dvst":
        return np.column_stack(rating_X(t, "dv")[:, :4].T.tolist() + rating_X(t, "st").T.tolist())
    c, p = net(t, "", s).to_numpy(float), net(t, "p_", s).to_numpy(float)
    return np.column_stack([c, p, g * c, g * p, t["home"]])


done = T[T["margin"].notna()]
alone = {}
preds = {}
for s in ["pts", "epa", "sr", "dv", "dv_nosit", "dv8", "dvall", "dvst", "st", "elo", "kal"]:
    rows = []
    for S in range(2012, 2026):
        tr = done[(done["season"] >= FIRST_TRAIN_SEASON) & (done["season"] < S)]
        te = done[done["season"] == S]
        b = np.linalg.lstsq(rating_X(tr, s), tr["margin"].to_numpy(float), rcond=None)[0]
        sig = model.fit_sigma(rating_X(tr, s) @ b, tr["margin"])
        rows.append(pd.DataFrame({"event_id": te["event_id"], "season": S, "wk": te["wk"], "margin": te["margin"],
                                  "pred": rating_X(te, s) @ b, "sigma": sig}))
    r = pd.concat(rows)
    preds[s] = r
    y = model.outcome(r["margin"])
    l = model.log_loss(y, model.prob(r["pred"], r["sigma"]))
    wk = r["wk"].to_numpy()
    alone[s] = {"log_loss": float(l.mean()), "wk1_4": float(l[wk <= 4].mean()), "wk5_13": float(l[(wk > 4) & (wk <= 13)].mean()),
                "wk14p": float(l[wk > 13].mean()),
                "rmse": float(np.sqrt(((r["pred"] - r["margin"]) ** 2).mean())),
                "acc": float(((r["pred"] > 0) == (r["margin"] > 0))[r["margin"] != 0].mean())}
    print("alone", s, {k: round(v, 4) for k, v in alone[s].items()}, flush=True)
res["alone"] = alone
# paired comparison dv vs epa alone
y = model.outcome(preds["dv"]["margin"])
d = model.log_loss(y, model.prob(preds["dv"]["pred"], preds["dv"]["sigma"])) - model.log_loss(y, model.prob(preds["epa"]["pred"], preds["epa"]["sigma"]))
res["alone_dv_minus_epa"] = {"delta": float(d.mean()), "ci": model._boot_ci(np.asarray(d)),
                             "better": int((pd.Series(np.asarray(d)).groupby(preds["dv"]["season"].to_numpy()).mean() < 0).sum())}
print("dv - epa alone", res["alone_dv_minus_epa"])
json.dump(res, open(os.path.join(OUT, "results.json"), "w"), indent=1)
