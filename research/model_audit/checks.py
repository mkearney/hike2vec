"""The audit's checks on the finished table: what's missing, which inputs overlap, whether outliers matter, and whether the
forecasts have a sensible spread.

usage: HIKE2VEC_LEAGUE=nfl python research/model_audit/checks.py STATE.pkl      (research/play_grades/build.py makes the file)"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "play_grades"))
from lib import SEASONS, ahead, change, load, margin_loss      # noqa: E402

from hike2vec import model      # noqa: E402
from hike2vec.config import COLLEGE, FIRST_TRAIN_SEASON      # noqa: E402


def missing(T: pd.DataFrame, P: pd.DataFrame, members: dict):
    """Finished games with no plays, and team-games with no known starting quarterback, by season. If the gaps were random,
    a model couldn't tell from the season, week, level, and team strength which games have them (AUC 0.5)."""
    D = T[T["margin"].notna()].reset_index(drop=True)
    none = ~D["event_id"].astype(str).isin(set(P["event_id"].astype(str)))
    print("games with no plays:", int(none.sum()), "of", len(D), none.groupby(D["season"]).sum().loc[lambda s: s > 0].to_dict())
    qb = pd.concat([D.loc[D[f"{s}_qb_id"].isna(), "season"] for s in "ab"]).value_counts().sort_index()
    print("team-games with no starting quarterback:", int(qb.sum()), qb.to_dict())
    if none.sum() > 50:
        fbs = lambda c: np.array([(members.get(s, {}).get(t) or {}).get("level") == "FBS" for s, t in zip(D["season"], D[c])])  # noqa: E731
        X = np.column_stack([D["season"], D["wk"], fbs("home_id"), fbs("away_id"), D["a_elo"], D["b_elo"]]).astype(float)
        folds = StratifiedKFold(5, shuffle=True, random_state=0)
        p = cross_val_predict(HistGradientBoostingClassifier(max_iter=100, random_state=0), X, none, cv=folds, method="predict_proba")[:, 1]
        print(f"how well a model can tell which games have no plays: AUC {roc_auc_score(none, p):.2f} (0.5 if they were random)")


def overlap(T: pd.DataFrame, draws: int = 200):
    """Variance inflation (how much of an input the others already say; 1 is none, over 10 is a lot), each weight in points
    per standard deviation, and how the weight moves when the training seasons are redrawn."""
    D = T[T["margin"].notna() & (T["season"] >= FIRST_TRAIN_SEASON)].reset_index(drop=True)
    m = model.Linear().fit(D)
    X, y, w, S = m._X(D), D["margin"].to_numpy(float), model.recency(D), D["season"].to_numpy()
    C, rng, B = np.corrcoef(X, rowvar=False), np.random.default_rng(0), []
    for _ in range(draws):
        i = np.concatenate([np.flatnonzero(S == s) for s in rng.choice(np.unique(S), len(np.unique(S)))])
        B.append(Ridge(alpha=m.m.alpha_, fit_intercept=False).fit(X[i] / m.sd, y[i], sample_weight=None if w is None else w[i]).coef_)
    B, ev = np.array(B), np.linalg.eigvalsh(C)
    print(f"\ncondition number {np.sqrt(ev[-1] / ev[0]):.1f}")
    print(pd.DataFrame({"input": m.names(), "VIF": np.diag(np.linalg.pinv(C)).round(1), "points per sd": m.m.coef_.round(2),
                        "spread when redrawn": B.std(0).round(2), "changes sign, %": (100 * np.minimum((B > 0).mean(0), (B < 0).mean(0))).round()}).to_string(index=False))


class Cut(model.Linear):
    """The linear model with outliers held back: training margins capped, or games it missed by three sds dropped. Capping
    shrinks every forecast, so one number puts them back on the scale of the real margins."""
    def __init__(self, cap=None, drop=False):
        self.cap, self.drop = cap, drop

    def fit(self, t):
        cut = t if self.cap is None else t.assign(margin=t["margin"].clip(-self.cap, self.cap))
        if self.drop:
            e = t["margin"] - model.Linear().fit(t).predict(t)
            cut = t[e.abs() < 3 * e.std()]
        super().fit(cut)
        p = super().predict(t)
        self.scale = (p * t["margin"]).sum() / (p * p).sum()
        return self

    def predict(self, t):
        return super().predict(t) * self.scale


def outliers(T: pd.DataFrame, full: pd.DataFrame):
    e = full["margin"] - full["pred"]
    z = ((e - e.mean()) / e.std()).abs()
    print(f"\nmisses: sd {e.std():.2f}, skew {e.skew():.2f}, excess kurtosis {e.kurt():.2f}; {100 * (z > 2).mean():.1f}% past 2 sd "
          f"(a bell curve has 4.6), {100 * (z > 3).mean():.2f}% past 3 (0.27), {(z > 4).sum()} past 4")
    tests = {"margins capped at 21": lambda: Cut(21), "capped at 28": lambda: Cut(28), "capped at 35": lambda: Cut(35), "3-sd misses dropped": lambda: Cut(drop=True)}
    ours = margin_loss(ahead(T, Cut))
    for name, make in tests.items():
        print(f"  {name}: log loss {change(margin_loss(ahead(T, make)), ours, full['season'], 5)}")


def spread(full: pd.DataFrame):
    """Actual margins against forecasts (a slope of 1 is right), and win probabilities against how often they came true."""
    b = np.polyfit(full["pred"], full["margin"], 1)
    print(f"\nforecasts: sd {full['pred'].std():.1f}, slope of the result on the forecast {b[0]:.3f}, home bias {-b[1]:+.2f}")
    line = -full["home_line"].astype(float)
    has = line.notna()
    print(f"closing line on {has.sum():,} games: sd {line.std():.1f}, ours {full.loc[has, 'pred'].std():.1f}, correlation {line.corr(full['pred']):.3f}")
    sig = pd.Series([model.fit_sigma(d["pred"], d["margin"]) if len(d := full[full["season"] < s]) > 500 else model.DEFAULT_SIGMA for s in SEASONS], SEASONS)
    p, y = model.prob(full["pred"], full["season"].map(sig)), model.outcome(full["margin"])
    t = pd.DataFrame({"p": p, "y": y}).groupby(np.minimum((p * 10).astype(int), 9)).agg(games=("y", "size"), forecast=("p", "mean"), won=("y", "mean"))
    luck = (np.sqrt(t["forecast"] * (1 - t["forecast"]) / t["games"]) * 0.8 * t["games"]).sum() / t["games"].sum()
    print(t.round(3).to_string(), f"\naverage gap {((t['won'] - t['forecast']).abs() * t['games']).sum() / t['games'].sum():.4f}, and luck alone makes {luck:.4f}")


if __name__ == "__main__":
    st = load(sys.argv[1])
    print("college" if COLLEGE else "NFL")
    missing(st["T"], st["P"], st["members"])
    overlap(st["T"])
    full = ahead(st["T"], model.Linear)
    outliers(st["T"], full)
    spread(full)
