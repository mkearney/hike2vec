"""In-game win probability, and the browser copy of it and of expected points. The NFL and college each get their own.

Before every play, the chance that the team with the ball goes on to win. Two models each make a forecast, and the
answer is their average in log-odds.

The first is a gradient boosted classifier. Its inputs are the score difference, the clock, down, distance, field
position, expected points, timeouts left, who gets the ball after halftime, home field, and the pregame forecast (the
game model's predicted margin; for past games, the season-ahead backtest's blend). It learns from every play since
2012 how much each of these matters at each point in a game. Score difference, expected points, the pregame forecast,
and the team's own timeouts can only push its chances up, and the other team's timeouts only down (monotonic
constraints).

The second is a formula with eight numbers in it (``formula``). It treats the rest of the game as a random walk: the
expected final margin is the lead plus the drive's expected points plus what's left of the pregame forecast, and the
spread around it shrinks with the square root of the time left. Every play shares the same eight numbers, so it can't
pick up the noise the trees do, but it can't bend to fit odd spots either. In the season-ahead backtest, their average
beats the trees alone in every season in both leagues, and it's as good as the formula alone or better
(research/play_grades.md).

The score difference also enters scaled by exp(4 x share of the game played), so a 7-point lead late is a different
number from a 7-point lead early. The pregame forecast enters as is: the trees learn how fast it fades. (Scaling it
down by the time played, as some models do, makes a late-game forecast near zero look like a pick'em at kickoff, and
the trees then split on its sign everywhere.)

The live game page runs this model in the browser, along with the expected points model (epa.py) for EPA on each
play. ``export`` writes the trees of both as plain lists, and the formula's eight numbers (artifacts/nfl/live_model.json).
``forest_predict`` is the same walk through the trees that the browser does.

College gets its own model, fit on college plays, with three changes. Its play text names the team that called a
timeout by school ("Timeout Texas, clock 02:00"), so callers are matched to a team by name. College overtime has no
clock: each team gets the ball at the 25 in turn, so a 7-point lead there is far from safe. The trees priced those
plays worse than a coin flip in the backtest, so overtime gets a small logistic regression of its own (the score
difference, capped at 8 points, expected points, and the pregame forecast), and the trees learn from regulation only.
"""
from __future__ import annotations

import gzip
import json
import pickle
import re

import numpy as np
import pandas as pd
from scipy.special import expit, logit, ndtr

from .config import ARTIFACTS, COLLEGE, RAW, today
from .epa import offense_plays

WP_PATH = ARTIFACTS / "wp_model.pkl"
LIVE_PATH = ARTIFACTS / "live_model.json"        # the browser copy: EP + WP trees
WP_BACKTEST = ARTIFACTS / "wp_backtest.json"
FIRST = 2012                                      # first season with a season-ahead pregame forecast
FIRST_TEST = 2016                                 # graded seasons start here

# the trees' inputs. The formula also uses ``sr``: how often each offense's plays have worked so far (``frame``)
FEATURES = ["diff", "pre", "diff_time", "ep", "gsec", "hsec", "down", "togo", "yl100", "to_pos", "to_def",
            "home", "recv2", "ot"]
INPUTS = FEATURES + ["sr"]
MONO = [1, 1, 1, 1, 0, 0, 0, 0, 0, 1, -1, 0, 0, 0]
PARAMS = dict(max_iter=200, learning_rate=0.05, max_leaf_nodes=16, min_samples_leaf=2000, l2_regularization=1.0,
              early_stopping=False, random_state=0)
EP_FEATURES = ["down", "togo", "yl100", "hsec", "goal_to_go", "two_min", "log_togo"]   # epa._X

# older play text spells some teams its own way ("Timeout #1 by HST")
ABBR_ALIAS = {"HST": "HOU", "BLT": "BAL", "ARZ": "ARI", "CLV": "CLE", "SL": "STL", "WAS": "WSH", "JAC": "JAX",
              "LA": "LAR"}
RE_TIMEOUT = re.compile(r"Timeout #\d+ by ([A-Z]{2,4})")
# college: "Timeout Texas, clock 02:00", "Timeout MIAMI (OH), clock 00:38" (app.js has the same pattern)
RE_TIMEOUT_C = re.compile(r"^\s*Timeout\s+(?:#\d+\s+by\s+)?(.+?)\s*(?:,|\bclock\b|$)", re.I)
TEAM_KEYS = ("location", "displayName", "shortDisplayName", "abbreviation", "name")


def norm(s) -> str:
    """A team name for matching: lowercase letters and digits only ("Miami (OH)" -> "miamioh")."""
    return re.sub(r"[^a-z0-9]", "", str(s or "").lower())


def _dice(a: str, b: str) -> float:
    """Overlap of two strings' letter pairs (1 = the same pairs)."""
    A, B = {a[i:i + 2] for i in range(len(a) - 1)}, {b[i:i + 2] for i in range(len(b) - 1)}
    return 2 * len(A & B) / (len(A) + len(B)) if A and B else 0.0


def caller_side(c: str, home: set[str], away: set[str]) -> str | None:
    """Which team a college timeout's caller names: "h", "a", or None. An exact name first, then the closer of the
    two by letter pairs, since stats crews shorten names ("EASTRN MICHIGAN", "NO DAKOTA ST")."""
    if not c:
        return None
    if c in home:
        return "h"
    if c in away:
        return "a"
    sh, sa = max((_dice(c, x) for x in home), default=0), max((_dice(c, x) for x in away), default=0)
    return None if max(sh, sa) < 0.5 or sh == sa else "h" if sh > sa else "a"


def college_names() -> dict[str, set[str]]:
    """College: ESPN team id -> the names its timeouts can go by (school, full name, short name, abbreviation,
    nickname), from every season's cached standings."""
    out: dict[str, set[str]] = {}
    for f in sorted((RAW / "standings").glob("*.json.gz")):
        try:
            d = json.loads(gzip.open(f).read())
        except Exception:
            continue
        for conf in d.get("children", []):
            entries = list((conf.get("standings") or {}).get("entries", []))
            for sub in conf.get("children", []):
                entries += (sub.get("standings") or {}).get("entries", [])
            for e in entries:
                t = e.get("team") or {}
                if t.get("id"):
                    out.setdefault(str(t["id"]), set()).update(norm(t.get(k)) for k in TEAM_KEYS if t.get(k))
    return out


# ------------------------------------------------------------------ features
def game_secs(q, clock):
    """Seconds left in regulation (overtime: seconds left in overtime)."""
    q = np.asarray(q, float)
    c = np.asarray(clock, float)
    return np.where(q >= 5, c, (4 - np.clip(q, 1, 4)) * 900 + c)


def diff_time(diff, gsec, ot):
    played = np.where(np.asarray(ot) > 0, 1.0, np.clip(1 - np.asarray(gsec, float) / 3600, 0, 1))
    return np.asarray(diff, float) * np.exp(4 * played)


def timeouts(p: pd.DataFrame, games: pd.DataFrame, college: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Timeouts the home and away teams have used in the current half before each play (overtime counts anew)."""
    if college:
        g = games.set_index("event_id")
        names = college_names()
        caller = p["text"].fillna("").str.extract(RE_TIMEOUT_C)[0]
        hit = caller.notna().to_numpy()
        c = caller[hit].map(norm).to_numpy()
        hid = p.loc[hit, "event_id"].map(g["home_id"]).to_numpy()
        aid = p.loc[hit, "event_id"].map(g["away_id"]).to_numpy()
        side = [caller_side(x, names.get(str(h), set()), names.get(str(a), set())) for x, h, a in zip(c, hid, aid)]
        th, ta = pd.Series(0.0, index=p.index), pd.Series(0.0, index=p.index)
        th[hit] = [float(x == "h") for x in side]
        ta[hit] = [float(x == "a") for x in side]
    else:
        ab = games.set_index("event_id")[["home_abbr", "away_abbr"]]
        alias = lambda a: ABBR_ALIAS.get(a, a)  # noqa: E731
        caller = p["text"].fillna("").str.extract(RE_TIMEOUT)[0].map(alias)
        th = (caller == p["event_id"].map(ab["home_abbr"]).map(alias)).astype(float)
        ta = (caller == p["event_id"].map(ab["away_abbr"]).map(alias)).astype(float)
    key = [p["event_id"], p["half"]]
    return (th.groupby(key).cumsum() - th).to_numpy(), (ta.groupby(key).cumsum() - ta).to_numpy()


SR_N, SR_MEAN = 20, 0.45        # success rates start each game with 20 plays at the usual rate


def success_gap(p: pd.DataFrame) -> np.ndarray:
    """Before each play, the home offense's success rate so far in the game minus the away offense's, in tenths. A
    play is a success when it adds expected points. Zero for plays that haven't been graded (no ``success``)."""
    if "success" not in p:
        return np.zeros(len(p))
    o = offense_plays(p)
    home = o["off"] == o["home_id"]

    def rate(side):
        n, k = pd.Series(0.0, index=p.index), pd.Series(0.0, index=p.index)
        n[o.index[side]], k[o.index[side]] = 1.0, o.loc[side, "success"]
        n, k = (x.groupby(p["event_id"]).cumsum() - x for x in (n, k))
        return (k + SR_N * SR_MEAN) / (n + SR_N)
    return 10 * (rate(home) - rate(~home)).to_numpy()


def frame(p: pd.DataFrame, games: pd.DataFrame, pre_home: pd.Series | None, college: bool | None = None) -> pd.DataFrame:
    """One row per play with a down, from the offense's view: the model's inputs, the season, and whether the
    offense won. ``p`` is the play table after epa.prepare and epa.add_epa (it needs ``ep``). ``pre_home`` maps
    event_id to the pregame predicted margin for the home team (games without one get 0)."""
    college = COLLEGE if college is None else college
    g = games.set_index("event_id")
    p = p.sort_values(["event_id", "i"]).reset_index(drop=True)
    used_h, used_a = timeouts(p, games, college)
    sr = success_gap(p)
    # score before the play: the cleaned running score after the play before it
    hs0 = p.groupby("event_id")["hs_c"].shift().fillna(0).to_numpy(float)
    as0 = p.groupby("event_id")["as_c"].shift().fillna(0).to_numpy(float)
    # the team that ran the first play from scrimmage received the opening kickoff; the other gets the second half's
    first_off = p[p["down"].between(1, 4) & p["off"].notna()].groupby("event_id")["off"].first()
    ok = (p["down"].between(1, 4) & p["yl100"].between(1, 99) & p["togo"].gt(0) & p["off"].notna()
          & (p["kind"] != "other") & p["q"].notna() & p["clock"].notna() & p["ep"].notna()).to_numpy()
    p = p[ok].copy()
    used_h, used_a, hs0, as0, sr = used_h[ok], used_a[ok], hs0[ok], as0[ok], sr[ok]
    home = (p["off"] == p["home_id"]).to_numpy()
    neutral = p["event_id"].map(g["neutral"]).fillna(False).astype(bool).to_numpy()
    ot = (p["q"].to_numpy(float) >= 5).astype(float)
    cap = np.where(ot > 0, 2, 3)
    to_h, to_a = np.clip(cap - used_h, 0, 3), np.clip(cap - used_a, 0, 3)
    if college:      # one timeout per team in each overtime period
        to_h, to_a = np.where(ot > 0, 1, to_h), np.where(ot > 0, 1, to_a)
    diff = np.where(home, hs0 - as0, as0 - hs0)
    pre_h = p["event_id"].map(pre_home).fillna(0).to_numpy(float) if pre_home is not None else np.zeros(len(p))
    gsec = game_secs(p["q"], p["clock"])
    recv2 = ((p["half"].to_numpy() == 1) & (p["event_id"].map(first_off).to_numpy() != p["off"].to_numpy())).astype(float)
    hp, ap = p["event_id"].map(g["home_pts"]).to_numpy(float), p["event_id"].map(g["away_pts"]).to_numpy(float)
    won = np.where(hp == ap, np.nan, np.where(home, hp > ap, ap > hp).astype(float))
    return pd.DataFrame({
        "event_id": p["event_id"].to_numpy(), "season": p["season"].to_numpy(), "q": p["q"].to_numpy(float),
        "diff": diff, "pre": np.where(home, pre_h, -pre_h), "diff_time": diff_time(diff, gsec, ot),
        "ep": p["ep"].to_numpy(float), "gsec": gsec, "hsec": p["hsec"].to_numpy(float),
        "down": p["down"].to_numpy(float), "togo": np.clip(p["togo"].to_numpy(float), 1, 30),
        "yl100": p["yl100"].to_numpy(float), "to_pos": np.where(home, to_h, to_a), "to_def": np.where(home, to_a, to_h),
        "home": np.where(neutral, 0.5, home.astype(float)), "recv2": recv2, "ot": ot,
        "sr": np.where(home, sr, -sr), "won": won})


OT_CLOCK = 600          # college overtime has no clock: every overtime play is priced as if 10:00 were left


def college_ot(p: pd.DataFrame, ep_model) -> pd.DataFrame:
    """College: give overtime plays a fixed clock (ESPN lists them at 0:00 or 15:00) and expected points to match.
    The browser does the same."""
    from .epa import _X
    m = (p["q"] >= 5).to_numpy()
    if not m.any():
        return p
    p = p.copy()
    p.loc[m, "clock"] = OT_CLOCK
    p.loc[m, "hsec"] = OT_CLOCK
    ok = m & p["down"].between(1, 4).to_numpy() & p["yl100"].between(1, 99).to_numpy() & p["togo"].gt(0).to_numpy()
    p.loc[ok, "ep"] = ep_model.predict(_X(p.loc[ok, "down"], p.loc[ok, "togo"].clip(lower=1), p.loc[ok, "yl100"], p.loc[ok, "hsec"]))
    return p


def pregame_margins() -> pd.Series:
    """The season-ahead backtest's pregame margin (home team's view) for every game since 2012."""
    bt = pd.read_pickle(ARTIFACTS / "backtest.pkl").drop_duplicates("event_id")
    return pd.Series(bt["blend"].to_numpy(float), index=bt["event_id"].astype(str))


# ------------------------------------------------------------------ model
OT_FEATURES = ["diff_ot", "ep", "pre"]


def ot_frame(F: pd.DataFrame) -> pd.DataFrame:
    return F.assign(diff_ot=np.clip(F["diff"].to_numpy(float), -8, 8))


def fit_ot(F: pd.DataFrame, features: list[str] = OT_FEATURES):
    """College overtime: logistic regression on overtime plays."""
    from sklearn.linear_model import LogisticRegression
    m = ot_frame(F[(F["ot"] > 0) & F["won"].notna()])
    return LogisticRegression(C=1.0).fit(m[features].to_numpy(float), m["won"].to_numpy(int))


def fit(F: pd.DataFrame, features: list[str] = FEATURES):
    from sklearn.ensemble import HistGradientBoostingClassifier
    m = F[F["won"].notna()]
    mono = [MONO[FEATURES.index(f)] for f in features]
    model = HistGradientBoostingClassifier(**PARAMS, monotonic_cst=mono)
    model.fit(m[features].to_numpy(float), m["won"].to_numpy(int))
    return model


# where the formula's fit starts, and how far each number can move from there (as a multiple)
FORM0 = {"pre": 1.9, "fade": 0.8, "recv2": 0.5, "lead": 0.9, "success": 2.0, "sd": 22.0, "floor": 0.01, "kneel": 0.7}
FORM_BOUNDS = {"pre": (0, 4), "fade": (0.1, 4), "recv2": (-10, 10), "lead": (-4, 4), "success": (-4, 4), "sd": (0.3, 3),
               "floor": (0.1, 10), "kneel": (0, 2)}


def formula(F, c: dict) -> np.ndarray:
    """How many standard deviations ahead the offense is expected to finish. ``F`` holds INPUTS by name, and ``c`` the
    eight fitted numbers:

    * pre, fade: what a point of the pregame forecast is worth at kickoff, and how fast that fades with the clock.
    * recv2: what getting the second-half kickoff is worth.
    * lead, success: a lead, and plays that have worked, are signs of a better team than the forecast had, so both
      count for a little more while there's time left.
    * sd, floor: the spread of the margin with a whole game left, and the share of a game's spread that never goes away.
    * kneel: how much of the time a team could kneel away late in a game counts as already gone. Each down left burns
      5 seconds, and 42 more unless the other team has a timeout to stop the clock."""
    f = np.clip(F["gsec"] / 3600, 0, 1)
    ot = F["ot"] > 0
    m = (F["diff"] + F["ep"] + c["pre"] * F["pre"] * np.maximum(f, 1e-9) ** c["fade"] + c["recv2"] * F["recv2"]
         + f * (c["lead"] * F["diff"] * np.where(ot, 1.0, 1 - f) + c["success"] * F["sr"]))
    k = 4 - F["down"]
    burn = np.where((F["diff"] > 0) & (F["gsec"] <= 900) & ~ot, np.maximum(k - F["to_def"], 0) * 42 + 5 * k, 0.0)
    left = np.where(ot, f, np.clip(np.maximum(F["gsec"] - c["kneel"] * burn, 1) / 3600, 0, 1))
    return m / (c["sd"] * np.sqrt(left + c["floor"]))


def fit_formula(F: pd.DataFrame, n: int = 150_000) -> dict:
    """The formula's eight numbers, by maximum likelihood on up to ``n`` plays drawn at random. (Every play in a game
    shares its result, so more plays add little.)"""
    from scipy.optimize import minimize
    from scipy.special import log_ndtr
    m = F[F["won"].notna()]
    if len(m) > n:
        m = m.iloc[np.sort(np.random.default_rng(0).choice(len(m), n, replace=False))]
    d, won = {k: m[k].to_numpy(float) for k in INPUTS}, m["won"].to_numpy(float)
    start = np.array(list(FORM0.values()))

    def loss(x):
        z = formula(d, dict(zip(FORM0, x * start)))
        return -(won * log_ndtr(z) + (1 - won) * log_ndtr(-z)).mean()
    x = minimize(loss, np.ones(len(start)), method="L-BFGS-B", bounds=[FORM_BOUNDS[k] for k in FORM0]).x
    return {k: round(float(v), 6) for k, v in zip(FORM0, x * start)}


MIX = 0.6               # the formula's share of the average. Anything from 0.5 to 0.7 scores about the same


def mix(trees_log_odds, z, share: float = MIX) -> np.ndarray:
    """The average of the two models' log-odds, as a probability. ``z``: what ``formula`` returns."""
    p = np.clip(ndtr(z), 1e-6, 1 - 1e-6)
    return expit(share * logit(p) + (1 - share) * trees_log_odds)


class Mix:
    """The trees and the formula together, called like a classifier on a matrix of INPUTS. A matrix of FEATURES alone
    works too: that leaves out how well each offense has played so far, so only the state of the game counts. Win
    probability added is measured that way (swings.py). Otherwise a good play would also earn credit for raising the
    model's opinion of the team."""

    def __init__(self, trees, form: dict, share: float = MIX):
        self.trees, self.form, self.share = trees, form, share

    def predict_proba(self, X) -> np.ndarray:
        X = np.asarray(X, float)
        F = {"sr": 0.0, **dict(zip(INPUTS, X.T))}
        p = mix(self.trees.decision_function(X[:, :len(FEATURES)]), formula(F, self.form), self.share)
        return np.column_stack([1 - p, p])


def _ll(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def calibration(y, p, bins: int = 10) -> list[dict]:
    edges = np.linspace(0, 1, bins + 1)
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & (p < hi if hi < 1 else p <= hi)
        if m.sum():
            out.append({"lo": round(float(lo), 2), "hi": round(float(hi), 2), "n": int(m.sum()),
                        "pred": float(p[m].mean()), "obs": float(y[m].mean())})
    return out


def backtest_season(F: pd.DataFrame, s: int, sigma: float, college: bool) -> pd.DataFrame:
    """Every play of season s, predicted by models trained only on earlier seasons: the mix ("full"), each half of it,
    the mix without the pregame forecast ("bare"), and the pregame forecast held fixed all game ("pre")."""
    no_pre = [f for f in FEATURES if f != "pre"]
    F = F[F["won"].notna()]
    tr, te = F[F["season"] < s], F[F["season"] == s]
    reg = tr[tr["ot"] == 0] if college else tr       # college overtime has a model of its own
    lo = fit(reg).decision_function(te[FEATURES].to_numpy(float))
    lo_bare = fit(reg, no_pre).decision_function(te[no_pre].to_numpy(float))
    z = formula(te, fit_formula(reg)).to_numpy()
    z_bare = formula(te.assign(pre=0.0), fit_formula(reg.assign(pre=0.0))).to_numpy()
    out = pd.DataFrame({"season": s, "q": te["q"].to_numpy(), "event_id": te["event_id"].to_numpy(), "y": te["won"].to_numpy(),
                        "full": mix(lo, z), "trees": expit(lo), "formula": ndtr(z), "bare": mix(lo_bare, z_bare),
                        "pre": ndtr(te["pre"].to_numpy(float) / sigma)})
    ot = (te["ot"] > 0).to_numpy()
    if college and ot.any():
        X = ot_frame(te[ot])
        nb = [f for f in OT_FEATURES if f != "pre"]
        p = fit_ot(tr).predict_proba(X[OT_FEATURES].to_numpy(float))[:, 1]
        out.loc[ot, ["full", "trees", "formula"]] = np.column_stack([p, p, p])
        out.loc[ot, "bare"] = fit_ot(tr, nb).predict_proba(X[nb].to_numpy(float))[:, 1]
    print(f"  win probability backtest {s}: {len(te)} plays", flush=True)
    return out


def backtest(F: pd.DataFrame, sigma: float = 13.5, college: bool | None = None) -> dict:
    """Season-ahead, play by play: each season from 2016 is predicted by a model trained only on earlier seasons
    (backtest_season). (Scaling the log-odds by one number fitted on earlier seasons' out-of-sample predictions was
    tried, and didn't help: the best number swings from season to season. research/wp_calibration.md has that and the
    other fixes tried.)"""
    college = COLLEGE if college is None else college
    return score_backtest([backtest_season(F, int(s), sigma, college) for s in sorted(F["season"].unique()) if s >= FIRST_TEST])


def score_backtest(rows: list[pd.DataFrame]) -> dict:
    """wp_backtest.json from the seasons' predictions: accuracy overall and by quarter, and calibration."""
    G = pd.concat(rows, ignore_index=True)
    y = G["y"].to_numpy(float)

    def score(k):
        return {"log_loss": float(_ll(y, G[k]).mean()), "brier": float(((G[k] - y) ** 2).mean())}
    by_q = {}
    for q, lab in ((1, "Q1"), (2, "Q2"), (3, "Q3"), (4, "Q4"), (5, "OT")):
        m = ((G["q"] >= 5) if q == 5 else (G["q"] == q)).to_numpy()
        if m.any():
            by_q[lab] = {k: float(_ll(y[m], G.loc[m, k]).mean()) for k in ("full", "bare", "pre")} | {"n": int(m.sum())}
    cal = calibration(y, G["full"].to_numpy())
    ece = sum(c["n"] * abs(c["pred"] - c["obs"]) for c in cal) / len(G)
    return {"seasons": [int(G["season"].min()), int(G["season"].max())], "plays": int(len(G)),
            "games": int(G["event_id"].nunique()), "full": score("full"), "trees": score("trees"),
            "formula": score("formula"), "bare": score("bare"), "pre": score("pre"), "by_quarter": by_q, "calibration": cal,
            "ece": float(ece), "run": str(today())}


# ------------------------------------------------------------------ browser export
def trees(model) -> dict:
    """A fitted HistGradientBoosting model as plain trees. Each tree is four lists over its nodes: feature (-1 for a
    leaf), threshold (or the leaf's value), left child, right child. A row goes left when its value is <= the
    threshold. The output is base + the sum of the leaves it lands in (log-odds for the classifier)."""
    out = []
    for it in model._predictors:
        f, t, lt, rt = [], [], [], []
        for n in it[0].nodes:
            if n["is_leaf"]:
                f.append(-1); t.append(round(float(n["value"]), 6)); lt.append(0); rt.append(0)  # noqa: E702
            else:
                f.append(int(n["feature_idx"])); t.append(float(n["num_threshold"]))  # noqa: E702
                lt.append(int(n["left"])); rt.append(int(n["right"]))  # noqa: E702
        out.append([f, t, lt, rt])
    return {"base": float(np.ravel(model._baseline_prediction)[0]), "trees": out}


def forest_predict(spec: dict, X: np.ndarray) -> np.ndarray:
    """The browser's tree walk (live.js), in Python: base plus the leaf each row reaches in every tree."""
    X = np.asarray(X, float)
    out = np.full(len(X), spec["base"])
    for f, t, lt, rt in spec["trees"]:
        for r in range(len(X)):
            k = 0
            while f[k] >= 0:
                k = lt[k] if X[r, f[k]] <= t[k] else rt[k]
            out[r] += t[k]
    return out


def export(ep_model, wp, bt: dict | None = None, ot=None, rates: dict | None = None) -> dict:
    from .epa import model_id
    spec = {"version": 1, "trained": str(today()),
            "ep": {"features": EP_FEATURES, "id": model_id(), **trees(ep_model)},
            "wp": {"features": FEATURES, **trees(wp.trees), "form": wp.form, "share": wp.share}}
    if ot is not None:      # college overtime: log-odds = intercept + coef . features
        spec["ot"] = {"features": OT_FEATURES, "coef": [round(float(c), 6) for c in ot.coef_[0]],
                      "intercept": round(float(ot.intercept_[0]), 6)}
    if rates:               # what 4th-down tries, kicks, and punts lead to (fourth.py)
        spec["fourth"] = rates
    if bt:
        spec["backtest"] = {k: bt[k] for k in ("seasons", "plays", "games", "full", "ece")}
    LIVE_PATH.write_text(json.dumps(spec, separators=(",", ":")))
    return spec


def load():
    return pickle.loads(WP_PATH.read_bytes()) if WP_PATH.exists() else None


def train(P: pd.DataFrame, games: pd.DataFrame, ep_model, run_backtest: bool = False) -> dict:
    """Fit the win probability model on every season since 2012 (with the backtest first when asked or missing),
    then write the browser copy of it and of the expected points model. Returns the backtest summary."""
    pre = pregame_margins()
    P = P[(P["season"] >= FIRST) & P["event_id"].isin(pre.index)]
    if COLLEGE:
        P = college_ot(P, ep_model)
    F = frame(P, games, pre)
    if run_backtest or not WP_BACKTEST.exists():
        sig = json.loads((ARTIFACTS / "blend.json").read_text()).get("sigma", 13.5) if (ARTIFACTS / "blend.json").exists() else 13.5
        bt = backtest(F, sigma=sig)
        WP_BACKTEST.write_text(json.dumps(bt, indent=1))
        from .model_cards import stamp
        stamp("wp_backtest")
    else:
        bt = json.loads(WP_BACKTEST.read_text())
    reg = F[F["ot"] == 0] if COLLEGE else F
    wp = Mix(fit(reg), fit_formula(reg))
    ot = fit_ot(F) if COLLEGE else None
    WP_PATH.write_bytes(pickle.dumps(wp))
    rates = None
    if not COLLEGE:
        from . import fourth
        late = P["season"] > P["season"].max() - fourth.SEASONS
        rates = fourth.fit(fourth.snaps(P[late], games, pre))
    export(ep_model, wp, bt, ot, rates)
    from .model_cards import stamp
    stamp("wp")
    return bt


def ready() -> bool:
    """True when the win probability model and its browser copy exist and were built on the saved EP model.
    Expected points is one of the model's inputs and rides along in the browser copy, so a refit EP model (after a
    parser fix, say) means both get rebuilt."""
    if not (LIVE_PATH.exists() and WP_PATH.exists()):
        return False
    from .epa import model_id
    return json.loads(LIVE_PATH.read_text())["ep"].get("id") == model_id()
