"""The audit's checks on the prospect table and its models: what's blank and for whom, which inputs drift, which overlap, whether
the chances match what happened, and whether the models overfit.

usage: HIKE2VEC_LEAGUE=cfb python research/prospect_audit/checks.py STATE.pkl      (build.py makes the file; about four minutes)"""
import os
import pickle
import sys
from multiprocessing import get_context
from pathlib import Path

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"                                 # one season per process beats several threads on one season
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np      # noqa: E402
import pandas as pd      # noqa: E402

from hike2vec import draft, prospects as P      # noqa: E402

T = pickle.loads(Path(sys.argv[1]).read_bytes())["T"]
D, S, NOW = P.draft_rows(T), P.success_rows(T), int(T["season"].max())
D = D[D["eligible"]]


def blanks():
    """An input that's blank more often for one group than the other can stand in for the answer. Birth dates were the worst."""
    B = pd.read_parquet(draft.BIOS).drop_duplicates("athlete_id", keep="last").set_index("athlete_id")["dob"].notna()
    b = T["athlete_id"].map(B).fillna(False).astype(bool)
    past = T["season"].between(2012, NOW - 1)
    print(f"birth date on file: drafted {b[past & T['drafted']].mean():.1%}, not drafted {b[past & ~T['drafted']].mean():.1%}, this season's players {b[T['season'] == NOW].mean():.1%}")
    rows = []
    for c in P.FEATURES:
        x = T[c].astype(float)
        old, new = x[T["season"].between(NOW - 4, NOW - 1)], x[T["season"] == NOW]
        a = P._auc(np.r_[np.zeros(len(old)), np.ones(len(new))], np.r_[old.fillna(-1e9), new.fillna(-1e9)])
        rows.append((c, x[past & T["drafted"]].isna().mean(), x[past & ~T["drafted"]].isna().mean(), old.isna().mean(), new.isna().mean(), max(a, 1 - a)))
    r = pd.DataFrame(rows, columns=["input", "blank, drafted", "blank, not", "blank, last four", "blank, now", "tells this season apart"]).set_index("input")
    print("inputs blank most unevenly, or that drift the most (0.5 is no drift):")
    print(r[((r["blank, drafted"] - r["blank, not"]).abs() > 0.05) | (r["tells this season apart"] > 0.54)].round(2).to_string())
    w = T["wt_listed"].dropna()
    end = (w % 5 == 0).groupby([T["drafted"], T["season"] == NOW]).mean()
    print(f"weights ending in 0 or 5: drafted {end[True, False]:.0%}, not {end[False, False]:.0%}, this season {end[False, True]:.0%}")


def overlap():
    """How far each input can be worked out from the others, and whether the weights the site shows keep their sign when the
    classes are drawn again."""
    from sklearn.linear_model import LogisticRegression
    F = [c for c in P.FEATURES if S[c].nunique() > 1]
    Z = P._glm().fit_transform(S[F])
    R = np.linalg.pinv(np.corrcoef(Z.T) + 1e-6 * np.eye(len(F)))
    vif = pd.Series(np.diag(R), index=F).sort_values(ascending=False)
    stats = vif[~vif.index.str.startswith("pos_")]                         # each position follows from the others by design
    print(f"inputs at least 90 percent explained by the others, positions aside: {(stats > 10).sum()} of {len(stats)}, led by {list(stats.index[:8])}")
    years, B = S["season"].unique(), []
    for i in range(20):
        r = np.random.default_rng(i)
        x = pd.concat([S[S["season"] == y] for y in r.choice(years, len(years))])
        B.append(P._glm(LogisticRegression(C=0.005, max_iter=4000)).fit(x[F], x["success"])[-1].coef_[0])
    B = pd.DataFrame(B, columns=F)
    b = P.SuccessModel().fit(S).coefficients()                              # smallest first; the page shows four and six
    show = [*b.index[:4], *b.index[-6:]]
    print("weights on the site, over 20 draws of the classes: mean, and how often the sign holds")
    print(pd.DataFrame({"weight": B[show].mean(), "same sign": np.maximum((B[show] > 0).mean(), (B[show] < 0).mean())}).round(2).to_string())


def ahead(Y):
    """One draft predicted from earlier seasons. With no season, every draft predicted by a model that has already seen it.
    ``free`` is the chance of being drafted before a season is held to a usual draft's total."""
    tr, te = (D, D[D["season"] >= P.FIRST_TEST]) if Y is None else (D[D["season"] < Y], T[(T["season"] == Y) & T["eligible"]])
    m = P.DraftModel().fit(tr)
    out = te[["season", "grp", "pick_now", "drafted"]].join(m.predict(te))
    m.total = None
    return out.assign(free=m.predict(te)["p300"])


def regular(Y):
    tr, te = (S, S[S["season"] >= 2014]) if Y is None else (S[S["season"] <= Y - P.WINDOW], S[S["season"] == Y])
    return te[["season", "drafted", "success", "nfl_g_now"]].join(P.SuccessModel().fit(tr).predict(te))


def shuffled(seed):
    """The same models with each season's answers dealt out at random: there's nothing to learn, so AUC should be near 0.5."""
    r, Y = np.random.default_rng(seed), 2015 + seed % 11
    tr, te = D[D["season"].between(Y - 4, Y - 1)].copy(), D[D["season"] == Y]
    for i in tr.groupby("season").indices.values():
        j = r.permutation(i)
        for c in ("drafted", "pick_now"):
            v = tr[c].to_numpy().copy()
            v[i] = v[j]
            tr[c] = v
    return P._auc(te["drafted"], P.DraftModel().fit(tr).predict(te)["p300"])


def spread(g, s):
    n = g["season"].nunique()
    print("players a draft, forecast and real:", ", ".join(f"{k} {g[c].sum() / n:.1f} and {(g['pick_now'] <= t).sum() / n:.1f}"
          for k, c, t in (("top 10", "p10", 10), ("first round", "p32", 32), ("top 100", "p100", 100), ("drafted", "p300", 300),
                          ("drafted, not held to a total", "free", 300))))
    for c, y, name in (("p300", g["drafted"], "drafted"), ("p32", g["pick_now"] <= 32, "first round")):
        b = pd.cut(g[c], [0, 0.02, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1])
        print(f"chance of {name}, forecast and real:", ", ".join(f"{a:.2f}/{r:.2f} ({k:,.0f})" for a, r, k in pd.DataFrame({"p": g[c], "y": y}).groupby(b, observed=True).agg(a=("p", "mean"), r=("y", "mean"), k=("y", "size")).to_numpy()))
    d = g[g["drafted"]]
    e = P._pick_score(d["pick_now"]) - d["mu"]
    print(f"misses on where a drafted player goes: average {e.mean():.2f}, skew {e.skew():.2f}")
    b = pd.cut(s["exp_g"], [-1, 1, 5, 15, 30, 68])
    print("NFL games, forecast and real:", ", ".join(f"{a:.0f}/{r:.0f} ({k:,.0f})" for a, r, k in s.groupby(b, observed=True).agg(a=("exp_g", "mean"), r=("nfl_g_now", "mean"), k=("exp_g", "size")).to_numpy()))
    print(f"NFL regulars, forecast over real: {s['p_success'].sum() / s['success'].sum():.2f}, by class {(s.groupby('season')['p_success'].sum() / s.groupby('season')['success'].sum()).round(2).to_dict()}")


def by_season(d, y, p, f=P._ll):
    return np.mean([f(x[y], x[p]) for _, x in d.groupby("season")])


if __name__ == "__main__":
    blanks()
    with get_context("fork").Pool(os.cpu_count()) as pool:
        A = pool.map(ahead, [None, NOW, *range(NOW - 1, P.FIRST_TEST - 1, -1)], chunksize=1)
        R = pool.map(regular, [None, *range(int(S["season"].max()), 2013, -1)], chunksize=1)
        N = pool.map(shuffled, range(33), chunksize=1)
    now, g, s = A[1], pd.concat(A[2:]), pd.concat(R[1:])
    print(f"this season: {now['p300'].sum():.0f} drafted, and {now['free'].sum():.0f} before that's held to a usual draft's total")
    spread(g, s)
    print(f"drafted, log loss a season: {by_season(A[0], 'drafted', 'p300'):.4f} by a model that has seen the season, {by_season(g, 'drafted', 'p300'):.4f} by one that hasn't "
          f"(AUC {by_season(A[0], 'drafted', 'p300', P._auc):.3f} and {by_season(g, 'drafted', 'p300', P._auc):.3f})")
    picked = [x[x["drafted"]] for x in (A[0], g)]
    print("order of the drafted players, the same way: {:.2f} and {:.2f}".format(*(by_season(x, "draft_value", "pick_now", lambda v, k: P._spear(-v, k)) for x in picked)))
    print(f"NFL regular, the same way: {by_season(R[0], 'success', 'p_success'):.4f} and {by_season(s, 'success', 'p_success'):.4f}")
    print(f"shuffled answers, {len(N)} refits: AUC {np.mean(N):.2f} on average (standard error {np.std(N) / len(N) ** 0.5:.3f})")
    overlap()
