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


def _to_scoring_rows(pts: np.ndarray, p: pd.DataFrame, is_try: np.ndarray) -> np.ndarray:
    """Move points that land on a row ESPN doesn't mark as a scoring play to a scoring play with none, up to two
    rows away in the same half. In older games the running score often changes a row early or late (on the play
    before a touchdown, or on the try after it), which credits the wrong play."""
    pts = pts.copy()
    sc = p["scoring"].fillna(False).to_numpy(bool)
    ev, hf = p["event_id"].to_numpy(), p["half"].to_numpy()
    n = len(pts)
    for i in np.flatnonzero((pts != 0) & ~sc & ~(is_try & (np.abs(pts) <= 2))):
        for k in (1, -1, 2, -2):
            j = i + k
            if 0 <= j < n and ev[j] == ev[i] and hf[j] == hf[i] and sc[j] and pts[j] == 0:
                pts[j], pts[i] = pts[i], 0.0
                break
    return pts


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
    # ESPN's running score has blips in older games (a field goal shown for one play, then gone). Scores never go
    # down, so each side's score is cleaned to its suffix minimum, then its running maximum. The suffix minimum can't
    # survive a blip the other way: one timeout row showing 0-0 late in a game would wipe out every score before it
    # (10 games in 2026). So a 0-0 on a row that isn't a play, between two real scores, is treated as missing first.
    ev_s = p["event_id"]
    hs, as_ = p["hs"].astype(float), p["as"].astype(float)
    zero = (hs == 0) & (as_ == 0)
    before_h, before_a = hs.mask(zero).groupby(ev_s).ffill(), as_.mask(zero).groupby(ev_s).ffill()
    after_h, after_a = hs.mask(zero).groupby(ev_s).bfill(), as_.mask(zero).groupby(ev_s).bfill()
    blip = (zero & p["kind"].eq("other") & (before_h.fillna(0) + before_a.fillna(0) > 0)
            & (after_h >= before_h) & (after_a >= before_a))
    for side, s in (("hs", hs), ("as", as_)):
        s = s.mask(blip).groupby(ev_s).ffill()
        s = s[::-1].groupby(ev_s[::-1]).cummin()[::-1]
        p[side + "_c"] = s.groupby(ev_s).cummax()
    d_h = p.groupby("event_id")["hs_c"].diff().fillna(p["hs_c"]).to_numpy(float)
    d_a = p.groupby("event_id")["as_c"].diff().fillna(p["as_c"]).to_numpy(float)
    pts_home = d_h - d_a
    # touchdowns count 7 whether or not ESPN folds the extra point into the same row; the try itself counts 0
    low = p["text"].fillna("").str.lower()
    is_try = (p["type"].isin(["61", "62", "15", "16"]) | low.str.contains("extra point|two-point|conversion attempt")
              ) & ~low.str.contains("touchdown|yd rush|yard rush| pass from|yrd")
    pts_home = np.where(is_try.to_numpy() & (np.abs(pts_home) <= 2), 0.0, pts_home)
    if "scoring" in p:
        pts_home = _to_scoring_rows(pts_home, p, is_try.to_numpy())
    pts_home = np.where(np.abs(pts_home) >= 6, 7.0 * np.sign(pts_home), pts_home)
    p["dh"], p["da"] = d_h, d_a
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
