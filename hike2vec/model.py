"""Game models, the season-ahead backtest, and the blend.

* Linear game model: ridge regression of the home margin on team-feature differences (Elo, the margin rating, the
  play grade, the starting quarterback, rest and travel) and home field. College uses an Elo that starts over every
  season, and adds experience, talent, weather, last season's EPA rating, and how unproven the starting quarterback is.
  It has no intercept, so swapping the teams flips the forecast.
* Matchup network: a small multilayer perceptron on both teams' full feature vectors and the context, trained
  on both orientations of every game and averaged so it is antisymmetric too. An ensemble of five seeds.
* Blend: w * network + (1 - w) * linear. In the backtest each season's w comes only from earlier seasons.
* Rating-only baselines (Elo, adjusted points, Kalman), each calibrated to margins on the training seasons.

Win probability: P(win) = Phi(margin / sigma), sigma from out-of-sample residuals. Ties count as half a win.
"""
from __future__ import annotations

import json
import math
import pickle

import numpy as np
import pandas as pd
from scipy.stats import norm

from .config import ARTIFACTS, COLLEGE, FIRST_TEST_SEASON, FIRST_TRAIN_SEASON

NET_FEATS = ["pts_o", "pts_d", "epa_o", "epa_d", "p_pts_o", "p_pts_d", "p_epa_o", "p_epa_d", "gp", "elo",
             "kal", "qb_val", "qb_delta", "rest", "travel"]
N_SEEDS = 5
DEFAULT_SIGMA = 16.5 if COLLEGE else 13.5
MIN_GAIN = 1e-4        # log loss the network has to save on past seasons to get a share of the blend (choose_weight)
# training games count less the older they are: weight RECENT^(seasons before the newest training season). The NFL
# changes (home field fell after 2019, offenses got better), and the backtest prefers 0.8 to equal weights. College
# isn't tuned for it yet.
RECENT = None if COLLEGE else 0.8


def recency(t: pd.DataFrame):
    if RECENT is None or "season" not in t:
        return None
    s = t["season"].to_numpy(float)
    return RECENT ** (np.nanmax(s) - s)


# ------------------------------------------------------------------ design matrices
def g_weight(t: pd.DataFrame) -> np.ndarray:
    return np.clip((t["a_gp"].to_numpy(float) + t["b_gp"].to_numpy(float)) / 2 / 12.0, 0, 1)


# Ratings (ratings.snapshots) the linear model uses on top of Elo, the margin rating, and the play grade. College gets one:
# last season's EPA. It used to get eight, this season's and last season's points and EPA, each also scaled by games
# played ("g*"). They said nearly the same thing as each other, so their weights fought, and this one alone forecasts as
# well as all eight (research/model_audit.md). In the NFL, none of them help.
LIN_STATS = ("p_epa",) if COLLEGE else ()


def lin_names(stats=LIN_STATS) -> list[str]:
    return ([f"g*d_{s[2:]}_net" if s.startswith("g*") else f"d_{s}_net" for s in stats]
            + ["d_elo_season" if COLLEGE else "d_elo", "d_kal", "d_play", "d_qb_val", "d_qb_delta", "d_rest", "d_travel",
               "home", "home*playoff"])


LIN_NAMES = lin_names()


def lin_X(t: pd.DataFrame, stats=LIN_STATS) -> np.ndarray:
    """One column per name in lin_names, home minus away: net ratings (offense minus defense) for ``stats``, scaled by
    games played if the name starts with "g*"; then Elo in points (college: the season's, ratings.season_elo), the margin
    rating, the play grade, quarterback, rest, travel, and home field."""
    d = lambda c: (t["a_" + c] - t["b_" + c]).to_numpy(float)  # noqa: E731
    cols = []
    for s in stats:
        v = d(f"{s.removeprefix('g*')}_o") - d(f"{s.removeprefix('g*')}_d")
        cols.append(g_weight(t) * v if s.startswith("g*") else v)
    cols += [d("elo_season") if COLLEGE else d("elo") / 25, d("kal"), d("play"), d("qb_val"), d("qb_delta"), d("rest"),
             d("travel"), t["home"].to_numpy(float), (t["home"] * t["playoff"]).to_numpy(float)]
    return np.column_stack(cols).astype(float)


def net_X(t: pd.DataFrame, flip: bool = False) -> np.ndarray:
    a, b = ("b", "a") if flip else ("a", "b")
    A = np.column_stack([t[f"{a}_{c}"] for c in NET_FEATS])
    B = np.column_stack([t[f"{b}_{c}"] for c in NET_FEATS])
    home = -t["home"].to_numpy(float) if flip else t["home"].to_numpy(float)
    return np.column_stack([A, B, home, t["playoff"], t["wk"] / 22.0]).astype(float)


# ------------------------------------------------------------------ models
# College only: the weather inputs that made season-ahead forecasts better (weather.MATCHUP, research/weather.md)
LIN_WX = ["d_coldshock", "d_heatshock", "wind_pass", "wind_rush"] if COLLEGE else []


class Linear:
    """lin_X, plus LIN_WX when the training table has them (weather.attach). A table without them (the Matchups page's
    and the season simulations' made-up games) gets zeros: no weather effect. In college, also recruiting talent
    (talent.lin_cols), experience (grades.experience), and how unproven each starting quarterback is (qb.unproven) when
    the table has them; team states carry all three, so made-up games get them too."""

    def fit(self, t: pd.DataFrame):
        from sklearn.linear_model import RidgeCV
        self.wx = LIN_WX if all(c in t for c in LIN_WX) else []
        self.tal = bool(COLLEGE and "a_talent" in t and "b_talent" in t)
        self.exp = bool(COLLEGE and "a_exp" in t and "b_exp" in t)
        self.new = bool(COLLEGE and "a_qb_new" in t and "b_qb_new" in t)
        self.ros = bool(not COLLEGE and "a_roster" in t and t["a_roster"].abs().sum() > 0)
        self.lock = bool(not COLLEGE and "a_locked" in t and t["a_locked"].sum() > 0)
        X = self._X(t)
        self.sd = X.std(0) + 1e-9
        self.m = RidgeCV(alphas=np.logspace(-1, 4, 21), fit_intercept=False).fit(X / self.sd, t["margin"].to_numpy(float),
                                                                                  sample_weight=recency(t))
        self.coef = self.m.coef_ / self.sd
        return self

    def _X(self, t: pd.DataFrame) -> np.ndarray:
        X = lin_X(t, getattr(self, "stats", LIN_STATS))
        wx = getattr(self, "wx", [])      # models saved before weather was added have none
        if wx:
            X = np.column_stack([X] + [t[c].to_numpy(float) if c in t else np.zeros(len(t)) for c in wx])
        if getattr(self, "tal", False):  # models saved before talent was added have none
            from .talent import lin_cols
            X = np.column_stack([X] + (lin_cols(t) if "a_talent" in t else [np.zeros(len(t))] * 2))
        if getattr(self, "exp", False):  # home minus away once both teams have played this season, 0 before that
            X = np.column_stack([X, (t["a_exp"] - t["b_exp"]).fillna(0).to_numpy(float) if "a_exp" in t else np.zeros(len(t))])
        if getattr(self, "new", False):  # how unproven the starting quarterbacks are, home minus away
            X = np.column_stack([X, (t["a_qb_new"] - t["b_qb_new"]).to_numpy(float)])
        if getattr(self, "ros", False):  # NFL healthy roster value (roster.py), home minus away
            X = np.column_stack([X, (t["a_roster"] - t["b_roster"]).to_numpy(float) if "a_roster" in t else np.zeros(len(t))])
        if getattr(self, "lock", False):  # NFL final week: seed locked in (playoffs.final_week_locks), home minus away
            X = np.column_stack([X, (t["a_locked"] - t["b_locked"]).to_numpy(float) if "a_locked" in t else np.zeros(len(t))])
        return X

    def names(self) -> list[str]:
        """One name per column of _X, in order. The Matchups page (docs/assets/js/model.js, linX) builds its inputs from
        these."""
        n = lin_names(getattr(self, "stats", LIN_STATS)) + list(getattr(self, "wx", []))
        if getattr(self, "tal", False):
            n += ["d_talent", "d_talent/wk"]
        if getattr(self, "exp", False):
            n += ["d_exp"]
        if getattr(self, "new", False):
            n += ["d_qb_new"]
        if getattr(self, "ros", False):
            n += ["d_roster"]
        if getattr(self, "lock", False):
            n += ["d_locked"]
        return n

    def predict(self, t: pd.DataFrame) -> np.ndarray:
        return self._X(t) @ self.coef


class Net:
    def fit(self, t: pd.DataFrame, seeds: int = N_SEEDS):
        from sklearn.neural_network import MLPRegressor
        X = np.vstack([net_X(t), net_X(t, flip=True)])
        y = np.concatenate([t["margin"].to_numpy(float), -t["margin"].to_numpy(float)])
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-9
        Xn = (X - self.mu) / self.sd
        w = recency(t)
        w = None if w is None else np.concatenate([w, w])
        self.ms = [MLPRegressor(hidden_layer_sizes=(24, 12), alpha=3.0, learning_rate_init=0.003, max_iter=400,
                                early_stopping=True, validation_fraction=0.15, n_iter_no_change=25, random_state=s)
                   .fit(Xn, y, sample_weight=w) for s in range(seeds)]
        return self

    def _raw(self, X):
        Xn = (X - self.mu) / self.sd
        return np.mean([m.predict(Xn) for m in self.ms], axis=0)

    def predict(self, t: pd.DataFrame) -> np.ndarray:
        return (self._raw(net_X(t)) - self._raw(net_X(t, flip=True))) / 2

    def export(self) -> dict:
        return {"mu": self.mu.round(6).tolist(), "sd": self.sd.round(6).tolist(),
                "nets": [{"W": [w.round(5).tolist() for w in m.coefs_], "b": [b.round(5).tolist() for b in m.intercepts_]}
                         for m in self.ms]}


def _rating_X(t: pd.DataFrame, kind: str) -> np.ndarray:
    if kind == "elo":
        return np.column_stack([(t["a_elo"] - t["b_elo"]) / 25, t["home"]])
    if kind == "kalman":
        return np.column_stack([t["a_kal"] - t["b_kal"], t["home"]])
    g = g_weight(t)
    cur = (t["a_pts_o"] - t["a_pts_d"]) - (t["b_pts_o"] - t["b_pts_d"])
    pri = (t["a_p_pts_o"] - t["a_p_pts_d"]) - (t["b_p_pts_o"] - t["b_p_pts_d"])
    return np.column_stack([cur, pri, g * cur, g * pri, t["home"]])


class Rating:
    def __init__(self, kind):
        self.kind = kind

    def fit(self, t):
        X = _rating_X(t, self.kind)
        self.beta = np.linalg.lstsq(X, t["margin"].to_numpy(float), rcond=None)[0]
        return self

    def predict(self, t):
        return _rating_X(t, self.kind) @ self.beta


TOTAL_NAMES = ["scoring", "pace", "epa", "lg_total", "mismatch", "qbs"]


class Total:
    """Expected combined score, for predicted final scores. Its inputs are sums over the two teams: their scoring and
    pace ratings (how many more points and plays than average their games have, ratings.from_plays), their offenses'
    and defenses' EPA this season, and their starting quarterbacks' values. Then last season's league average, and the
    gap between the teams' margin ratings, since mismatches score more. With weather in the table (weather.attach), the
    roof, temperature, wind, rain, snow, and elevation are inputs too. The scoring and pace ratings replaced the
    adjusted points ratings: in the season-ahead backtest the typical miss went from 13.49 points to 13.42 in the NFL
    and from 16.82 to 16.60 in college (research/play_grades.md)."""

    def fit(self, t):
        from sklearn.linear_model import RidgeCV
        from .weather import WX
        self.wx = WX if all(c in t for c in WX) else []
        X = self._X(t)
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-9
        self.m = RidgeCV(alphas=np.logspace(-1, 3, 9)).fit((X - self.mu) / self.sd, t["total"].to_numpy(float),
                                                           sample_weight=recency(t))
        return self

    def _X(self, t):
        both = lambda c: (t["a_" + c] + t["b_" + c]).to_numpy(float)  # noqa: E731
        cols = [both("scoring"), both("pace"), both("epa_o") + both("epa_d"), t["lg_total"],
                (t["a_kal"] - t["b_kal"]).abs(), both("qb_val")]
        return np.column_stack(cols + [t[c] for c in self.wx]).astype(float)

    def predict(self, t):
        return self.m.predict((self._X(t) - self.mu) / self.sd)

    def export(self) -> dict:
        """The coefficients for the Matchups page (docs/assets/js/model.js), with average weather folded into the
        intercept."""
        k = len(TOTAL_NAMES)
        coef = self.m.coef_[:k] / self.sd[:k]
        return {"names": TOTAL_NAMES, "coef": np.round(coef, 6).tolist(),
                "b": round(float(self.m.intercept_ - coef @ self.mu[:k]), 6)}


# ------------------------------------------------------------------ scoring
def outcome(margin) -> np.ndarray:
    m = np.asarray(margin, float)
    return np.where(m > 0, 1.0, np.where(m < 0, 0.0, 0.5))


def prob(pred, sigma) -> np.ndarray:
    return np.clip(norm.cdf(np.asarray(pred, float) / sigma), 1e-4, 1 - 1e-4)


def log_loss(y, p) -> np.ndarray:
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def fit_sigma(pred, margin) -> float:
    y = outcome(margin)
    grid = np.arange(10.0, 24.01, 0.1)
    ll = [log_loss(y, prob(pred, s)).mean() for s in grid]
    return float(grid[int(np.argmin(ll))])


MODELS = [("elo", "Elo", "Elo"), ("points", "Adjusted points", "Adj. pts"), ("kalman", "Dynamic (Kalman) rating", "Kalman"),
          ("linear", "Linear game model", "Linear"), ("net", "Matchup network", "Net"), ("blend", "hike2vec blend", "Blend")]


def fit_all(train: pd.DataFrame) -> dict:
    return {"elo": Rating("elo").fit(train), "points": Rating("points").fit(train), "kalman": Rating("kalman").fit(train),
            "linear": Linear().fit(train), "net": Net().fit(train), "total": Total().fit(train)}


# Groups of inputs the backtest also leaves out of the linear model, one at a time, to see what each adds (ablation)
WITHOUT = {"qb": ("qb_val", "qb_delta", "qb_new") if COLLEGE else ("qb_val", "qb_delta"), "play": ("play",),
           **({"exp": ("exp",)} if COLLEGE else {})}


def backtest_season(t: pd.DataFrame, S: int) -> pd.DataFrame | None:
    """Every finished game of season S, predicted by models trained only on earlier seasons."""
    done = t[t["margin"].notna()]
    train = done[(done["season"] >= FIRST_TRAIN_SEASON) & (done["season"] < S)]
    test = done[done["season"] == S]
    if not len(test):
        return None
    M = fit_all(train)
    r = test[["season", "event_id", "wk", "stype", "margin", "home_line", "line_provider", "a_team", "b_team"]].copy()
    for k in ("elo", "points", "kalman", "linear", "net"):
        r[k] = M[k].predict(test)
    for k, cols in WITHOUT.items():
        off = lambda d: d.assign(**{f"{side}_{c}": 0.0 for side in "ab" for c in cols})  # noqa: E731, B023
        r[f"linear_no{k}"] = Linear().fit(off(train)).predict(off(test))
    r["total_pred"] = M["total"].predict(test)
    r["total"] = test["total"].to_numpy()
    print(f"  backtest {S}: {len(test)} games", flush=True)
    return r


def backtest(t: pd.DataFrame, last_season: int) -> pd.DataFrame:
    """Season-ahead, for every season since FIRST_TEST_SEASON."""
    out = [backtest_season(t, S) for S in range(FIRST_TEST_SEASON, last_season + 1)]
    return pd.concat([r for r in out if r is not None], ignore_index=True)


def choose_weight(bt: pd.DataFrame, sigma: float) -> float:
    """The network's share of the blend, from past forecasts. It gets one only if that would have lowered their log loss by
    MIN_GAIN. Without that, 0 against 0.1 comes down to the sixth decimal."""
    y = outcome(bt["margin"])
    grid = np.round(np.arange(0, 1.01, 0.1), 2)
    ll = [log_loss(y, prob(w * bt["net"] + (1 - w) * bt["linear"], sigma)).mean() for w in grid]
    best = int(np.argmin(ll))
    return float(grid[best]) if ll[0] - ll[best] >= MIN_GAIN else 0.0


def add_blend(bt: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Blend weight and sigma for each test season from earlier test seasons only."""
    bt = bt.copy()
    seasons = sorted(bt["season"].unique())
    bt["blend"] = np.nan
    bt["w_net"] = np.nan
    bt["sigma"] = DEFAULT_SIGMA
    for S in seasons:
        prev = bt[bt["season"] < S]
        sig = fit_sigma(prev["linear"], prev["margin"]) if len(prev) > 500 else DEFAULT_SIGMA
        w = choose_weight(prev, sig) if len(prev) > 500 else 0.5
        m = bt["season"] == S
        bt.loc[m, "blend"] = w * bt.loc[m, "net"] + (1 - w) * bt.loc[m, "linear"]
        bt.loc[m, "w_net"], bt.loc[m, "sigma"] = w, sig
    sig_all = fit_sigma(bt["linear"], bt["margin"])
    w_all = choose_weight(bt, sig_all)
    return bt, {"w_net": w_all, "sigma": sig_all}


def _boot_ci(d: np.ndarray, n: int = 2000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), (n, len(d)))
    m = d[idx].mean(1)
    return float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))


def summarize(bt: pd.DataFrame, line_sigma: float) -> dict:
    """backtest.json: log loss, Brier, accuracy and RMSE per model for all games, playoffs, and games with a
    closing line (the line included), plus the gap to the linear model with a bootstrap interval."""
    keys = [k for k, _, _ in MODELS]
    y_all = outcome(bt["margin"])
    subsets = {"all": np.ones(len(bt), bool), "playoffs": (bt["stype"] == 3).to_numpy(),
               "lines": bt["home_line"].notna().to_numpy()}
    res = {}
    for name, m in subsets.items():
        d = bt[m]
        y = y_all[m]
        sub = {}
        for k in keys + (["line"] if name == "lines" else []):
            pred = -d["home_line"].to_numpy(float) if k == "line" else d[k].to_numpy(float)
            sig = line_sigma if k == "line" else d["sigma"].to_numpy(float)
            p = prob(pred, sig)
            ll = log_loss(y, p)
            row = {"n": int(len(d)), "log_loss": float(ll.mean()), "brier": float(((p - y) ** 2).mean()),
                   "accuracy": float(((p > 0.5) == (y > 0.5))[y != 0.5].mean()),
                   "rmse": float(np.sqrt(((pred - d["margin"].to_numpy(float)) ** 2).mean()))}
            if k != "linear":
                ref = log_loss(y, prob(d["linear"].to_numpy(float), d["sigma"].to_numpy(float)))
                lo, hi = _boot_ci(ll - ref)
                row["vs_ref"] = {"ref": "linear", "delta": float((ll - ref).mean()), "lo": lo, "hi": hi}
            sub[k] = row
        res[name] = sub
    by_season = []
    for S, d in bt.groupby("season"):
        y = outcome(d["margin"])
        by_season.append({"season": int(S), "n": int(len(d)), **{k: float(log_loss(y, prob(d[k], d["sigma"])).mean()) for k in keys},
                          "w_net": float(d["w_net"].iloc[0])})
    lines = bt[bt["home_line"].notna()]
    return {"seasons": [int(bt["season"].min()), int(bt["season"].max())], "final": "blend",
            "models": [{"key": k, "label": l, "short": s} for k, l, s in MODELS] + [{"key": "line", "label": "Closing line (benchmark only)", "short": "Line"}],
            "subsets": res, "by_season": by_season, "line_sigma": line_sigma,
            "line_providers": lines.groupby("season")["line_provider"].first().to_dict() if len(lines) else {},
            "total_rmse": float(np.sqrt(((bt["total_pred"] - bt["total"]) ** 2).mean()))}


def ablation(bt: pd.DataFrame) -> dict:
    """ablation.json: for each group in WITHOUT, the linear model's log loss with it and without it."""
    y = outcome(bt["margin"])
    b = log_loss(y, prob(bt["linear"], bt["sigma"]))
    out = {}
    for k in WITHOUT:
        a = log_loss(y, prob(bt[f"linear_no{k}"], bt["sigma"]))
        lo, hi = _boot_ci(a - b)
        out[k] = {"n": int(len(bt)), "with": float(b.mean()), "without": float(a.mean()), "delta": float((a - b).mean()),
                  "lo": lo, "hi": hi}
    return out


def save_live(M: dict, meta: dict):
    (ARTIFACTS / "models.pkl").write_bytes(pickle.dumps(M))
    (ARTIFACTS / "blend.json").write_text(json.dumps(meta, indent=1))


def load_live():
    p = ARTIFACTS / "models.pkl"
    if not p.exists():
        return None, None
    return pickle.loads(p.read_bytes()), json.loads((ARTIFACTS / "blend.json").read_text())


def sigma_line(bt: pd.DataFrame) -> float:
    d = bt[bt["home_line"].notna()]
    return fit_sigma(-d["home_line"], d["margin"]) if len(d) else DEFAULT_SIGMA


def win_prob(margin: float, sigma: float) -> float:
    return 0.5 * (1 + math.erf(margin / sigma / math.sqrt(2)))
