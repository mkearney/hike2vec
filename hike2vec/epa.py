"""Expected points (EP) and expected points added (EPA) for every play.

EP is the average value of the next score in the same half, from the offense's view, given the down, distance,
field position and time left in the half: +7 for its touchdown, +3 for its field goal, -2 for a safety it gives
up, negative for the opponent's scores, 0 if nobody scores before halftime or the end of regulation. A gradient
boosted model learns it from every play since 2008. EPA is the change in EP across a play (or the points scored
on it, minus the EP before it). It is the standard football currency: a 5-yard gain is worth more on 3rd-and-4
than on 3rd-and-12, and an interception at midfield costs about four points.
"""
from __future__ import annotations

import hashlib
import pickle

import numpy as np
import pandas as pd

from .config import ARTIFACTS, COLLEGE

EP_PATH = ARTIFACTS / "ep_model.pkl"
EP_VERSION = ARTIFACTS / "ep_model.version"   # the parser version the model was fit on (parse.PARSE_VERSION)
SCRIM = ("pass", "rush")


def half_secs(q, clock):
    q = np.asarray(q, float)
    c = np.asarray(clock, float)
    return np.where((q == 1) | (q == 3), 900 + c, np.where(q >= 5, np.minimum(c, 600), c))


def _half(q):
    q = np.asarray(q, float)
    return np.where(q <= 2, 1, np.where(q <= 4, 2, 3))


def _X(down, togo, yl, hsec) -> np.ndarray:
    down = np.asarray(down, float)
    togo = np.clip(np.asarray(togo, float), 1, 30)
    yl = np.clip(np.asarray(yl, float), 1, 99)
    hsec = np.clip(np.asarray(hsec, float), 0, 1800)
    return np.column_stack([down, togo, yl, hsec, (togo >= yl).astype(float), (hsec < 120).astype(float),
                            np.log1p(togo)])


def _steady(v: np.ndarray, w: np.ndarray) -> np.ndarray:
    """One side's score after every row of a game. The feed's readings can jump ahead, drop to zero, or fall behind, for a
    row or a long stretch. A real score never goes down, so this keeps the readings that never do and that carry the
    most weight ``w`` together (the later ones win a tie), and carries each one forward."""
    best, back = {}, np.full(len(v), -1)
    for i, x in enumerate(v):
        got, at = max((b for u, b in best.items() if u <= x), default=(0.0, -1))
        back[i], best[x] = at, (got + w[i], i)
    i, out = max(best.values())[1], np.full(len(v), np.nan)
    while i >= 0:
        out[i], i = v[i], back[i]
    return pd.Series(out).ffill().fillna(0.0).to_numpy()


def _to_scoring_rows(d: np.ndarray, p: pd.DataFrame, is_try: np.ndarray) -> np.ndarray:
    """``d`` is what each side (home, away) scored on every row. The feed can post points well before the scoring play, or
    late, on the try or the kickoff. So points on a row ESPN doesn't mark as a scoring play move to the nearest one they
    fit in the same half: one with no points yet (or only its extra point), a field goal for three and a touchdown for
    more, and a passing or rushing touchdown only for the offense. Three points also fit a touchdown with four, which
    follows a field goal that didn't count."""
    d = d.copy()
    sc = p["scoring"].fillna(False).to_numpy(bool) & ~is_try
    fg = p["text"].fillna("").str.contains("field goal", case=False).to_numpy()
    td, home = p["type"].isin(["67", "68"]).to_numpy(), p["is_home"].to_numpy() == 1
    half = (~p[["event_id", "half"]].duplicated()).cumsum().to_numpy()
    for i, side in zip(*np.nonzero((d >= 3) & ~sc[:, None])):
        n = d[i, side]
        a, b = np.searchsorted(half, [half[i], half[i] + 1])
        fits = (d[a:b].max(axis=1) <= 2) & (fg[a:b] == (n < 6)) & (~td[a:b] | (home[a:b] == (side == 0)))
        near = a + np.flatnonzero(sc[a:b] & (fits | ((n == 3) & (d[a:b, side] == 4))))
        if len(near):
            j = min(near, key=lambda j: (abs(j - i), j < i))
            d[j, side], d[i, side] = d[j, side] + n, 0.0
    return d


def drop_repeats(p: pd.DataFrame) -> pd.DataFrame:
    """The play table without repeated rows. Some college games list a play, or a whole drive, more than once (24,580
    rows, most of them before 2014; one game lists the same drive 16 times). A real play can't share its clock, spot,
    down, distance, and text with an earlier one."""
    real = p["off"].notna() & p["kind"].ne("other") & p["text"].fillna("").str.strip().ne("")
    return p[~(real & p.duplicated(["event_id", "q", "clock", "down", "togo", "yl100", "off", "text"]))]


def prepare(plays: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    """Drop repeated rows, then add home/away, half, half-seconds and the next-score label to the play table."""
    g = games[["event_id", "home_id", "away_id"]]
    p = plays.merge(g, on="event_id", how="left")
    p = drop_repeats(p.sort_values(["event_id", "i"])).reset_index(drop=True)
    p["half"] = _half(p["q"].fillna(1))
    p["hsec"] = half_secs(p["q"].fillna(1), p["clock"].fillna(0))
    p["is_home"] = (p["off"] == p["home_id"]).astype(float)
    low = p["text"].fillna("").str.lower()
    is_try = ((p["type"].isin(["61", "62", "15", "16"]) | low.str.contains("extra point|two-point|conversion attempt"))
              & ~low.str.contains(r"touchdown| pass from|yrd|\d (?:yds?|yards?) ")).to_numpy()
    # what each side scored on every row, from ESPN's running score. Its readings on scoring plays are the most reliable, and
    # the ones on timeouts are the least, except at the end of the game.
    first = ~p["event_id"].duplicated().to_numpy()
    start = np.append(np.flatnonzero(first), len(p))
    w = np.where(p["kind"] == "other", 0.5, 1.0)
    w[start[1:] - 1] = 1.0
    if "scoring" in p:
        w[p["scoring"].fillna(False).to_numpy(bool)] = 3.0
    d = np.zeros((len(p), 2))
    for k, side in enumerate(("hs", "as")):
        s = p[side].astype(float).groupby(p["event_id"]).ffill().fillna(0.0).to_numpy(copy=True)
        fell = np.flatnonzero((np.diff(s, prepend=0.0) < 0) & ~first)
        for g in np.unique(np.searchsorted(start, fell, side="right")):
            a, b = start[g - 1], start[g]
            s[a:b] = _steady(s[a:b], w[a:b])
        d[:, k] = np.where(first, s, np.diff(s, prepend=0.0))
    if "scoring" in p:
        d = _to_scoring_rows(d, p, is_try)
    p["dh"], p["da"] = d[:, 0], d[:, 1]
    p["hs_c"], p["as_c"] = p.groupby("event_id")["dh"].cumsum(), p.groupby("event_id")["da"].cumsum()
    # touchdowns count 7 whether or not ESPN folds the extra point into the same row; the try itself counts 0
    pts_home = d[:, 0] - d[:, 1]
    pts_home = np.where(is_try & (np.abs(pts_home) <= 2), 0.0, pts_home)
    pts_home = np.where(np.abs(pts_home) >= 6, 7.0 * np.sign(pts_home), pts_home)
    # next score in the same half, from the home team's view, then flipped to each play's offense
    nxt = np.zeros(len(p))
    ev = p["event_id"].to_numpy()
    hf = p["half"].to_numpy()
    cur = 0.0
    for j in range(len(p) - 1, -1, -1):
        if j == len(p) - 1 or ev[j] != ev[j + 1] or hf[j] != hf[j + 1]:
            cur = 0.0
        if pts_home[j] != 0:
            cur = pts_home[j]
        nxt[j] = cur
    sign = np.where(p["is_home"] == 1, 1.0, -1.0)
    p["next_score"] = nxt * sign
    p["pts_off"] = pts_home * sign
    return p


def fit(p: pd.DataFrame):
    from sklearn.ensemble import HistGradientBoostingRegressor
    m = p[p["kind"].isin(SCRIM + ("special", "penalty")) & p["down"].between(1, 4) & p["yl100"].between(1, 99)
          & p["togo"].gt(0) & p["half"].lt(3) & p["off"].notna()]
    X = _X(m["down"], m["togo"], m["yl100"], m["hsec"])
    y = np.clip(m["next_score"].to_numpy(float), -7, 7)
    model = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.06, max_leaf_nodes=31, min_samples_leaf=300,
                                          random_state=0)
    model.fit(X, y)
    EP_PATH.write_bytes(pickle.dumps(model))
    from .parse import PARSE_VERSION
    EP_VERSION.write_text(f"{PARSE_VERSION}\n")
    from .model_cards import stamp
    stamp("ep")  # the Method page's "last trained" date
    return model


def load_model():
    return pickle.loads(EP_PATH.read_bytes()) if EP_PATH.exists() else None


def model_id() -> str | None:
    """A short fingerprint of the saved EP model. It changes whenever the model is refit, so the browser copy
    (winprob.export) can say which fit it was built from."""
    return hashlib.sha1(EP_PATH.read_bytes()).hexdigest()[:12] if EP_PATH.exists() else None


def stale() -> bool:
    """True when the EP model was fit on plays from an older parser (see parse.PARSE_VERSION)."""
    from .parse import PARSE_VERSION
    return not EP_VERSION.exists() or EP_VERSION.read_text().strip() != str(PARSE_VERSION)


def add_epa(p: pd.DataFrame, model) -> pd.DataFrame:
    """EP before and after every play with a valid down, EPA, and success (EPA > 0)."""
    p = p.copy()
    ok = (p["down"].between(1, 4) & p["yl100"].between(1, 99) & p["off"].notna() & (p["kind"] != "other")).to_numpy()
    if COLLEGE:   # college overtime is untimed possessions from the 25, a different game from the one EP describes
        ok = ok & (p["q"].fillna(1) <= 4).to_numpy()
    ep0 = np.full(len(p), np.nan)
    ep0[ok] = model.predict(_X(p.loc[ok, "down"], p.loc[ok, "togo"].clip(lower=1), p.loc[ok, "yl100"], p.loc[ok, "hsec"]))
    # state after the play = the start of the next play with a down in the same half (ESPN's own "end" state is
    # unreliable before 2022). No such play before halftime or the end of regulation -> EP 0.
    n = len(p)
    ev = p["event_id"].to_numpy()
    hf = p["half"].to_numpy()
    nxt = np.full(n, -1)
    last = -1
    for j in range(n - 1, -1, -1):
        if j < n - 1 and (ev[j] != ev[j + 1] or hf[j] != hf[j + 1]):
            last = -1
        nxt[j] = last
        if ok[j]:
            last = j
    has = nxt >= 0
    ep1 = np.zeros(n)
    ep1[has] = ep0[nxt[has]]
    off = p["off"].astype(object).to_numpy()
    flip = np.zeros(n, bool)
    flip[has] = off[nxt[has]] != off[has]
    ep1 = np.where(flip, -ep1, ep1)
    scored = (p["pts_off"] != 0).to_numpy()
    epa = np.where(scored, p["pts_off"].to_numpy(float) - ep0, ep1 - ep0)
    epa = np.where(ok, epa, np.nan)
    p["ep"] = ep0
    p["epa"] = epa
    p["success"] = (p["epa"] > 0).astype(float).where(p["epa"].notna())
    return p


def offense_plays(p: pd.DataFrame) -> pd.DataFrame:
    """Plays that count toward offense and defense rates: passes (dropbacks, sacks, scrambles) and runs with a valid
    EPA, excluding kneel-downs, spikes and plays wiped out by a penalty."""
    m = (p["kind"].isin(SCRIM) & p["epa"].notna() & ~p["kneel"] & ~p["spike"] & ~p["no_play"])
    return p[m]
