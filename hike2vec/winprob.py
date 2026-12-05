"""In-game win probability for the NFL, and the browser copy of it and of expected points.

Before every play, the chance that the team with the ball goes on to win. The inputs are the score difference, the
clock, down, distance, field position, expected points, timeouts left, who gets the ball after halftime, home field,
and the pregame forecast (the game model's predicted margin; for past games, the season-ahead backtest's blend). A
gradient boosted classifier learns from every play since 2012 how much each of these matters at each point in a game.
Score difference, expected points, the pregame forecast, and the team's own timeouts can only push its chances up,
and the other team's timeouts only down (monotonic constraints).

The score difference also enters scaled by exp(4 x share of the game played), so a 7-point lead late is a different
number from a 7-point lead early. The pregame forecast enters as is: the trees learn how fast it fades. (Scaling it
down by the time played, as some models do, makes a late-game forecast near zero look like a pick'em at kickoff, and
the trees then split on its sign everywhere.)

The live game page runs this model in the browser, along with the expected points model (epa.py) for EPA on each
play. ``export`` writes both as plain decision trees (artifacts/nfl/live_model.json), and ``forest_predict`` is the
same walk the browser does, so a test can check the copy against the fitted models.
"""
from __future__ import annotations

import json
import pickle
import re

import numpy as np
import pandas as pd

from .config import ARTIFACTS, today

WP_PATH = ARTIFACTS / "wp_model.pkl"
LIVE_PATH = ARTIFACTS / "live_model.json"        # the browser copy: EP + WP trees
WP_BACKTEST = ARTIFACTS / "wp_backtest.json"
FIRST = 2012                                      # first season with a season-ahead pregame forecast
FIRST_TEST = 2016                                 # graded seasons start here

FEATURES = ["diff", "pre", "diff_time", "ep", "gsec", "hsec", "down", "togo", "yl100", "to_pos", "to_def",
            "home", "recv2", "ot"]
MONO = [1, 1, 1, 1, 0, 0, 0, 0, 0, 1, -1, 0, 0, 0]
PARAMS = dict(max_iter=200, learning_rate=0.05, max_leaf_nodes=16, min_samples_leaf=2000, l2_regularization=1.0,
              early_stopping=False, random_state=0)
EP_FEATURES = ["down", "togo", "yl100", "hsec", "goal_to_go", "two_min", "log_togo"]   # epa._X

# older play text spells some teams its own way ("Timeout #1 by HST")
ABBR_ALIAS = {"HST": "HOU", "BLT": "BAL", "ARZ": "ARI", "CLV": "CLE", "SL": "STL", "WAS": "WSH", "JAC": "JAX",
              "LA": "LAR"}
RE_TIMEOUT = re.compile(r"Timeout #\d+ by ([A-Z]{2,4})")


# ------------------------------------------------------------------ features
def game_secs(q, clock):
    """Seconds left in regulation (overtime: seconds left in overtime)."""
    q = np.asarray(q, float)
    c = np.asarray(clock, float)
    return np.where(q >= 5, c, (4 - np.clip(q, 1, 4)) * 900 + c)


def diff_time(diff, gsec, ot):
    played = np.where(np.asarray(ot) > 0, 1.0, np.clip(1 - np.asarray(gsec, float) / 3600, 0, 1))
    return np.asarray(diff, float) * np.exp(4 * played)


def timeouts(p: pd.DataFrame, games: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Timeouts the home and away teams have used in the current half before each play (overtime counts anew)."""
    ab = games.set_index("event_id")[["home_abbr", "away_abbr"]]
    alias = lambda a: ABBR_ALIAS.get(a, a)  # noqa: E731
    caller = p["text"].fillna("").str.extract(RE_TIMEOUT)[0].map(alias)
    th = (caller == p["event_id"].map(ab["home_abbr"]).map(alias)).astype(float)
    ta = (caller == p["event_id"].map(ab["away_abbr"]).map(alias)).astype(float)
    key = [p["event_id"], p["half"]]
    return (th.groupby(key).cumsum() - th).to_numpy(), (ta.groupby(key).cumsum() - ta).to_numpy()


def frame(p: pd.DataFrame, games: pd.DataFrame, pre_home: pd.Series | None) -> pd.DataFrame:
    """One row per play with a down, from the offense's view: the model's features, the season, and whether the
    offense won. ``p`` is the play table after epa.prepare and epa.add_epa (it needs ``ep``). ``pre_home`` maps
    event_id to the pregame predicted margin for the home team (games without one get 0)."""
    g = games.set_index("event_id")
    p = p.sort_values(["event_id", "i"]).reset_index(drop=True)
    used_h, used_a = timeouts(p, games)
    # score before the play: the cleaned running score after the play before it
    hs0 = p.groupby("event_id")["hs_c"].shift().fillna(0).to_numpy(float)
    as0 = p.groupby("event_id")["as_c"].shift().fillna(0).to_numpy(float)
    # the team that ran the first play from scrimmage received the opening kickoff; the other gets the second half's
    first_off = p[p["down"].between(1, 4) & p["off"].notna()].groupby("event_id")["off"].first()
    ok = (p["down"].between(1, 4) & p["yl100"].between(1, 99) & p["togo"].gt(0) & p["off"].notna()
          & (p["kind"] != "other") & p["q"].notna() & p["clock"].notna() & p["ep"].notna()).to_numpy()
    p = p[ok].copy()
    used_h, used_a, hs0, as0 = used_h[ok], used_a[ok], hs0[ok], as0[ok]
    home = (p["off"] == p["home_id"]).to_numpy()
    neutral = p["event_id"].map(g["neutral"]).fillna(False).astype(bool).to_numpy()
    ot = (p["q"].to_numpy(float) >= 5).astype(float)
    cap = np.where(ot > 0, 2, 3)
    to_h, to_a = np.clip(cap - used_h, 0, 3), np.clip(cap - used_a, 0, 3)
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
        "home": np.where(neutral, 0.5, home.astype(float)), "recv2": recv2, "ot": ot, "won": won})


def pregame_margins() -> pd.Series:
    """The season-ahead backtest's pregame margin (home team's view) for every game since 2012."""
    bt = pd.read_pickle(ARTIFACTS / "backtest.pkl").drop_duplicates("event_id")
    return pd.Series(bt["blend"].to_numpy(float), index=bt["event_id"].astype(str))


# ------------------------------------------------------------------ model
def fit(F: pd.DataFrame, features: list[str] = FEATURES):
    from sklearn.ensemble import HistGradientBoostingClassifier
    m = F[F["won"].notna()]
    mono = [MONO[FEATURES.index(f)] for f in features]
    model = HistGradientBoostingClassifier(**PARAMS, monotonic_cst=mono)
    model.fit(m[features].to_numpy(float), m["won"].to_numpy(int))
    return model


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


def backtest(F: pd.DataFrame, sigma: float = 13.5) -> dict:
    """Season-ahead, play by play: each season from 2016 is predicted by a model trained only on earlier seasons.
    Compared with the same model without the pregame forecast, and with the pregame forecast alone (held fixed all
    game). (Scaling the log-odds by one number fitted on earlier seasons' out-of-sample predictions was tried, and
    didn't help: the best number swings from season to season. research/wp_calibration.md has that and the other
    fixes tried.)"""
    from scipy.stats import norm
    F = F[F["won"].notna()]
    no_pre = [f for f in FEATURES if f != "pre"]
    rows = []
    for s in sorted(F["season"].unique()):
        if s < FIRST_TEST:
            continue
        tr, te = F[F["season"] < s], F[F["season"] == s]
        full, bare = fit(tr), fit(tr, no_pre)
        rows.append(pd.DataFrame({"season": s, "q": te["q"].to_numpy(), "event_id": te["event_id"].to_numpy(),
                                  "y": te["won"].to_numpy(),
                                  "full": full.predict_proba(te[FEATURES].to_numpy(float))[:, 1],
                                  "bare": bare.predict_proba(te[no_pre].to_numpy(float))[:, 1],
                                  "pre": norm.cdf(te["pre"].to_numpy(float) / sigma)}))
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
            "games": int(G["event_id"].nunique()), "full": score("full"), "bare": score("bare"),
            "pre": score("pre"), "by_quarter": by_q, "calibration": cal, "ece": float(ece), "run": str(today())}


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
    """The browser's tree walk (app.js), in Python: base plus the leaf each row reaches in every tree."""
    X = np.asarray(X, float)
    out = np.full(len(X), spec["base"])
    for f, t, lt, rt in spec["trees"]:
        for r in range(len(X)):
            k = 0
            while f[k] >= 0:
                k = lt[k] if X[r, f[k]] <= t[k] else rt[k]
            out[r] += t[k]
    return out


def export(ep_model, wp, bt: dict | None = None) -> dict:
    spec = {"version": 1, "trained": str(today()),
            "ep": {"features": EP_FEATURES, **trees(ep_model)},
            "wp": {"features": FEATURES, **trees(wp)}}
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
    F = frame(P[(P["season"] >= FIRST) & P["event_id"].isin(pre.index)], games, pre)
    if run_backtest or not WP_BACKTEST.exists():
        bt = backtest(F)
        WP_BACKTEST.write_text(json.dumps(bt, indent=1))
        from .model_cards import stamp
        stamp("wp_backtest")
    else:
        bt = json.loads(WP_BACKTEST.read_text())
    wp = fit(F)
    WP_PATH.write_bytes(pickle.dumps(wp))
    export(ep_model, wp, bt)
    from .model_cards import stamp
    stamp("wp")
    return bt


def ready() -> bool:
    return LIVE_PATH.exists() and WP_PATH.exists()
