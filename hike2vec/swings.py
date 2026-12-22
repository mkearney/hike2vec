"""How much every play moved the game: the change in the offense's chance to win, from an even start. NFL only.

The change on a play is the win probability right after it minus the win probability before it, measured so that only
the play itself moves it (``after_states``). After is usually the next snap, flipped to the offense's side when the
other team has it, with timeouts as they stood before the play. After a score, it's the receiving team's first down at
the average kickoff spot, so tries, returns, and onside kicks don't count. On 4th down, before is the chance of going
for it (``fourth_down``), so the coach's choice to go doesn't count. The last snap before halftime or overtime, and any
play with an ungraded play behind it, count zero.

Every game is scored as if the teams were even at kickoff (``Even``). With the real pregame forecast, a heavy
favorite's good plays were already expected, so its players got less credit for them. From an even start, a player's
numbers predict the next season better (research/wpa.md).

Win probability runs 0 to 1, so +0.15 is 15 percentage points of one game. It comes from the fitted in-game model
(winprob.py), so a season's numbers are in-sample, the way public win probability added usually is.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from . import epa, winprob

RE_KICK = re.compile(r"\bkicks\b")                       # kickoffs and free kicks: "J.Tucker kicks 65 yards from BLT 35"
RE_TRY = re.compile(r"extra point|two-point|conversion", re.I)
RE_XP_MISS = re.compile(r"extra point is (?:no good|blocked)", re.I)


class Even:
    """The live win probability model with two even teams: averaged over a slight edge and home field each way. (The
    model's trees split at a pregame forecast of zero, so a forecast of exactly zero reads as a slight underdog.)"""
    def __init__(self, model):
        self.model = model

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        c = {f: k for k, f in enumerate(winprob.FEATURES)}
        out = 0.0
        for pre in (0.75, -0.75):
            for home in (0, 1):
                Z = X.copy()
                Z[:, c["pre"]], Z[:, c["home"]] = pre, home
                out = out + self.model.predict_proba(Z) / 4
        return out


def leverage(X: np.ndarray, model) -> np.ndarray:
    """What a point is worth: the change in win probability from one more point on the scoreboard."""
    c = {f: k for k, f in enumerate(winprob.FEATURES)}
    p = []
    for d in (2, -2):
        Z = X.copy()
        Z[:, c["diff"]] += d
        Z[:, c["diff_time"]] = winprob.diff_time(Z[:, c["diff"]], Z[:, c["gsec"]], Z[:, c["ot"]])
        p.append(model.predict_proba(Z)[:, 1])
    return np.maximum((p[0] - p[1]) / 4, 1e-5)


def grade(P: pd.DataFrame, games: pd.DataFrame, model=None, ep_model=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Every play with a down, and every kickoff. ``P`` is the play table after epa.prepare and epa.add_epa.

    Plays: event_id, i, off, q, wp (the offense's chance before the snap), wp_after, after_kind (how the after number
    was measured; see ``after_states``), wp_go (on 4th downs, the chance if the team goes for it; see ``fourth_down``),
    lev (``leverage``), and up3 and miss (on field goal tries, the chance after a make and after a miss).

    Kickoffs: event_id, i, recv (the receiving team), lev, and d (see ``kickoffs``)."""
    model = model or winprob.load()
    ep_model = ep_model or epa.load_model()
    if model is None or ep_model is None:
        raise FileNotFoundError("no fitted win probability or expected points model (run the pipeline's train step)")
    model = Even(model)
    F = winprob.frame(P, games, None)
    p = P.sort_values(["event_id", "i"]).reset_index(drop=True)
    ok = (p["down"].between(1, 4) & p["yl100"].between(1, 99) & p["togo"].gt(0) & p["off"].notna()
          & (p["kind"] != "other") & p["q"].notna() & p["clock"].notna() & p["ep"].notna()).to_numpy()
    if ok.sum() != len(F) or not (F["event_id"].to_numpy() == p.loc[ok, "event_id"].to_numpy()).all():
        raise ValueError("win probability frame doesn't line up with the play table")
    out = pd.DataFrame({"event_id": F["event_id"].astype(str).to_numpy(), "i": p.loc[ok, "i"].to_numpy(),
                        "off": p.loc[ok, "off"].astype(str).to_numpy(), "q": F["q"].to_numpy()})
    if not len(F):
        return (out.assign(wp=[], wp_after=[], after_kind=[], wp_go=[], lev=[], up3=[], miss=[]),
                pd.DataFrame(columns=["event_id", "i", "recv", "lev", "d"]))
    X = F[winprob.FEATURES].to_numpy(float)
    out["wp"] = model.predict_proba(X)[:, 1]
    out["wp_after"], out["after_kind"], starts = after_states(p, ok, X, F["won"].to_numpy(float), model, ep_model)
    out["wp_go"] = fourth_down(p, ok, X, model, ep_model, starts)
    out["lev"] = leverage(X, model)
    out["up3"], out["miss"] = field_goals(p, ok, X, model, ep_model, starts)
    return out, kickoffs(p, ok, X, out["wp"].to_numpy(), games, model, ep_model, starts)


def after_states(p: pd.DataFrame, ok: np.ndarray, X: np.ndarray, won: np.ndarray, model, ep_model):
    """Win probability right after each graded play (``p[ok]``, features ``X``), from its offense's view, measured so
    that only the play itself moves it. Returns the numbers and how each was measured:

    * "next": the next snap, with each team's timeouts as they stood before the play, so a timeout called after the
      whistle doesn't count. Flipped when the other team has the ball.
    * "kickoff": the play was followed by a score and a kick (a touchdown, a pick six, a safety). The receiving team's
      first down at the season's average start after a kickoff (or free kick, after a safety), with the clock at the
      kick. A kicked extra point counts as good. Return yards, onside recoveries, and missed kicks belong to the
      special teams, not to the play before them.
    * "result": the game's last graded play: 1, 0, or 0.5 for a tie.
    * "half_end", "period_end": the last snap before halftime, or of regulation before overtime. The break (and the
      overtime coin toss) moves win probability for reasons that have nothing to do with the play.
    * "gap": a play the data doesn't grade (no down or field position, as in older scoring summaries) sits between
      this one and the next snap, so the change isn't this play's alone.
    """
    c = {f: k for k, f in enumerate(winprob.FEATURES)}
    fi = np.flatnonzero(ok)
    n = len(fi)
    ev = p["event_id"].to_numpy()
    off = p["off"].astype(str).to_numpy()
    home = p["home_id"].astype(str).to_numpy()
    q = p["q"].to_numpy(float)
    clock = p["clock"].to_numpy(float)
    yl = p["yl100"].to_numpy(float)
    season = p["season"].to_numpy()
    hs, as_ = p["hs_c"].to_numpy(float), p["as_c"].to_numpy(float)
    kind_p = p["kind"].astype(str).to_numpy()
    text = p["text"].fillna("").astype(str).to_numpy()

    # the next snap, with timeouts as they were before this play
    same = np.zeros(n, bool)
    same[:-1] = ev[fi[:-1]] == ev[fi[1:]]
    nxt = np.minimum(np.arange(n) + 1, n - 1)
    flip = same & (off[fi[nxt]] != off[fi])
    Xa = X[nxt].copy()
    Xa[:, c["to_pos"]] = np.where(flip, X[:, c["to_def"]], X[:, c["to_pos"]])
    Xa[:, c["to_def"]] = np.where(flip, X[:, c["to_pos"]], X[:, c["to_def"]])
    a = model.predict_proba(Xa)[:, 1]
    after = np.where(same, np.where(flip, 1 - a, a), np.where(np.isnan(won), 0.5, won))
    kind = np.where(same, "next", "result").astype(object)

    # what lies between each graded play and the next one: kickoffs, tries, ungraded plays
    r_of = np.cumsum(ok) - 1
    between = ~ok & (r_of >= 0)
    between[between] = ev[between] == ev[fi[r_of[between]]]
    kick = between & np.array([bool(RE_KICK.search(t)) for t in text])
    first_kick = np.full(n, -1)
    for j in np.flatnonzero(kick)[::-1]:
        first_kick[r_of[j]] = j
    gap_row = between & np.isin(kind_p, ["pass", "rush"]) & ~np.array([bool(RE_TRY.search(t)) for t in text])
    gap = np.zeros(n, bool)
    for j in np.flatnonzero(gap_row):
        r = r_of[j]
        if first_kick[r] < 0 or j < first_kick[r]:
            gap[r] = True

    # scores followed by a kick: who kicks, from the score change between the snap and the kick
    rows = []
    for r in np.flatnonzero(first_kick >= 0):
        j, k = fi[r], first_kick[r]
        h0, a0 = (hs[j - 1], as_[j - 1]) if j > 0 and ev[j - 1] == ev[j] else (0.0, 0.0)
        h1, a1 = hs[k - 1], as_[k - 1]
        dh, da = h1 - h0, a1 - a0
        if any(RE_XP_MISS.search(t) for t in text[j:k]):
            h1, a1 = h1 + (dh >= 6), a1 + (da >= 6)
        if dh >= 3 and da == 0:
            kicker_home, free = True, False
        elif da >= 3 and dh == 0:
            kicker_home, free = False, False
        elif dh == 2 and da == 0:
            kicker_home, free = False, True
        elif da == 2 and dh == 0:
            kicker_home, free = True, True
        else:
            continue
        if np.isnan(q[k]) or np.isnan(clock[k]):
            continue
        recv_home = not kicker_home
        recv_is_off = recv_home == (off[j] == home[j])
        start = np.nan          # where the receiving team's first snap came from, for the average
        if r + 1 < n and same[r] and "onside" not in text[k].lower() and (off[fi[r + 1]] == home[j]) == recv_home:
            start = yl[fi[r + 1]]
        rows.append((r, k, season[j], free, recv_home, recv_is_off, h1 - a1, start))
    starts = {"overall": 75.0, "free": 60.0}
    if rows:
        K = pd.DataFrame(rows, columns=["r", "k", "season", "free", "recv_home", "recv_is_off", "hdiff", "start"])
        kicks = K[~K["free"]]
        overall = kicks["start"].mean() if kicks["start"].notna().any() else 75.0
        by_season = kicks.groupby("season")["start"].agg(["mean", "count"])
        starts = {s_: (m if cnt >= 20 else overall) for s_, (m, cnt) in by_season.iterrows()}
        starts["overall"] = overall
        starts["free"] = K.loc[K["free"], "start"].mean() if K["free"].sum() >= 20 else overall - 15
        yl_k = np.where(K["free"], starts["free"], K["season"].map(starts).fillna(overall).to_numpy(float))
        r, k, own = K["r"].to_numpy(), K["k"].to_numpy(), K["recv_is_off"].to_numpy()
        qk, ck = q[k], clock[k]
        diff = np.where(K["recv_home"], K["hdiff"], -K["hdiff"])
        Xk = made_up(X, r, own, diff, qk, ck, np.ones(len(K)), np.full(len(K), 10.0), yl_k, ep_model)
        w = model.predict_proba(Xk)[:, 1]
        use = np.isin(kind[r], ["next", "result"])
        after[r[use]] = np.where(own, w, 1 - w)[use]
        kind[r[use]] = "kickoff"

    qa, qn = q[fi], q[fi[nxt]]
    kind[gap & np.isin(kind, ["next", "kickoff", "result"])] = "gap"
    kind[same & (qa <= 2) & (qn >= 3)] = "half_end"
    kind[same & (qa <= 4) & (qn >= 5)] = "period_end"
    return after, kind, starts


def made_up(X: np.ndarray, r: np.ndarray, own: np.ndarray, diff, q, clock, down, togo, yl, ep_model) -> np.ndarray:
    """Model features for made-up states after graded rows ``r`` of ``X``: the row's offense has the ball where
    ``own`` is true, the other team where it's false. ``diff`` is the score difference from the view of the team with
    the ball; ``q`` and ``clock`` set the time; ``down``, ``togo`` and ``yl`` the spot. Pregame forecast, home field,
    timeouts, and who gets the second-half kickoff carry over from row ``r``."""
    c = {f: k for k, f in enumerate(winprob.FEATURES)}
    q, clock = np.asarray(q, float), np.asarray(clock, float)
    gsec, hsec = winprob.game_secs(q, clock), epa.half_secs(q, clock)
    ot = (q >= 5).astype(float)
    down, togo, yl = (np.asarray(v, float) * np.ones(len(r)) for v in (down, togo, yl))
    Z = np.zeros((len(r), len(winprob.FEATURES)))
    Z[:, c["diff"]] = diff
    Z[:, c["pre"]] = np.where(own, X[r, c["pre"]], -X[r, c["pre"]])
    Z[:, c["diff_time"]] = winprob.diff_time(diff, gsec, ot)
    Z[:, c["ep"]] = ep_model.predict(epa._X(down, togo, yl, hsec)) if len(r) else []
    Z[:, c["gsec"]], Z[:, c["hsec"]] = gsec, hsec
    Z[:, c["down"]], Z[:, c["togo"]], Z[:, c["yl100"]] = down, np.clip(togo, 1, 30), yl
    Z[:, c["to_pos"]] = np.where(own, X[r, c["to_pos"]], X[r, c["to_def"]])
    Z[:, c["to_def"]] = np.where(own, X[r, c["to_def"]], X[r, c["to_pos"]])
    Z[:, c["home"]] = np.where(own, X[r, c["home"]], 1 - X[r, c["home"]])
    Z[:, c["recv2"]] = np.where(q <= 2, np.where(own, X[r, c["recv2"]], 1 - X[r, c["recv2"]]), 0)
    Z[:, c["ot"]] = ot
    return Z


TOGO_BINS = [0, 1, 2, 3, 4, 5, 7, 10, 15, 99]
# NFL 4th-down conversion rates for those distances (1, 2, 3, 4, 5, 6-7, 8-10, 11-15, 16+ yards), 2009-2026. Each run
# shrinks its own rates toward these with GO_PRIOR_N attempts of weight, so a single season (or a test) stays sensible.
GO_PRIOR = [0.66, 0.56, 0.49, 0.49, 0.46, 0.41, 0.33, 0.26, 0.15]
GO_PRIOR_N = 50


def fourth_down(p: pd.DataFrame, ok: np.ndarray, X: np.ndarray, model, ep_model, starts: dict) -> np.ndarray:
    """For every graded 4th-down snap, the win probability of going for it: the league's conversion rate from that
    distance times the chance with a first down at the sticks (a touchdown, when it's goal to go), plus the rest times
    the chance after turning it over on downs at the spot. NaN on other downs.

    The model's chance before a 4th down is an average over what teams usually do there, which is mostly punting. So
    a conversion measured from it credits the play with the coach's choice to go for it. Measured from this number
    instead, a 4th-down play gets credit only for beating the average attempt."""
    c = {f: k for k, f in enumerate(winprob.FEATURES)}
    fi = np.flatnonzero(ok)
    n = len(fi)
    out = np.full(n, np.nan)
    down, togo, yl = X[:, c["down"]], X[:, c["togo"]], X[:, c["yl100"]]
    ev, off = p["event_id"].to_numpy()[fi], p["off"].astype(str).to_numpy()[fi]
    kind = p["kind"].astype(str).to_numpy()[fi]
    text = p["text"].fillna("").astype(str).str.lower().to_numpy()[fi]
    pts = p["pts_off"].to_numpy(float)[fi] if "pts_off" in p else np.zeros(n)
    nd = p["down"].to_numpy(float)[fi]
    four = np.flatnonzero(down == 4)
    if not len(four):
        return out
    # conversion rate by distance, from every 4th-down run or pass that wasn't wiped out (fakes count, kneels don't)
    nxt = np.minimum(four + 1, n - 1)
    held = (ev[nxt] == ev[four]) & (off[nxt] == off[four]) & (nd[nxt] == 1) & (nxt != four)
    went = np.isin(kind[four], ["pass", "rush"]) & ~np.array(["no play" in t or "kneels" in t for t in text[four]])
    conv = held | (pts[four] >= 6)
    b = np.digitize(togo[four], TOGO_BINS[1:-1], right=True)
    made = np.bincount(b[went], weights=conv[went], minlength=len(GO_PRIOR))
    tried = np.bincount(b[went], minlength=len(GO_PRIOR))
    rate = (made + GO_PRIOR_N * np.array(GO_PRIOR)) / (tried + GO_PRIOR_N)
    pr = rate[b]
    # made-up states: a first down at the sticks (or a touchdown) and a turnover on downs at the spot
    q, clock = p["q"].to_numpy(float)[fi[four]], p["clock"].to_numpy(float)[fi[four]]
    diff = X[four, c["diff"]]
    gain = yl[four] - togo[four]
    td = gain <= 0
    yl_c = np.where(td, 75.0, gain)
    kick_yl = np.array([starts.get(s_, starts["overall"]) for s_ in p["season"].to_numpy()[fi[four]]], float)
    Zc = made_up(X, four, ~td, np.where(td, -(diff + 7), diff), q, clock, 1, np.where(td, 10, np.minimum(10, yl_c)),
                 np.where(td, kick_yl, yl_c), ep_model)
    yl_f = 100 - yl[four]
    Zf = made_up(X, four, np.zeros(len(four), bool), -diff, q, clock, 1, np.minimum(10, yl_f), yl_f, ep_model)
    wc = model.predict_proba(Zc)[:, 1]
    wc = np.where(td, 1 - wc, wc)
    wf = 1 - model.predict_proba(Zf)[:, 1]
    out[four] = pr * wc + (1 - pr) * wf
    return out


def field_goals(p: pd.DataFrame, ok: np.ndarray, X: np.ndarray, model, ep_model, starts: dict) -> tuple[np.ndarray, np.ndarray]:
    """For every field goal try, the kicking team's chance after a make (up three more, kicking off) and after a miss
    (the other team's ball at the spot of the kick, or its own 20 if that's farther out). NaN on other plays."""
    c = {f: k for k, f in enumerate(winprob.FEATURES)}
    fi = np.flatnonzero(ok)
    up3, miss = np.full(len(fi), np.nan), np.full(len(fi), np.nan)
    r = np.flatnonzero(p["kind"].iloc[fi].eq("special").to_numpy() & p["text"].iloc[fi].fillna("").str.contains("field goal", case=False).to_numpy())
    if len(r):
        q, clock = p["q"].to_numpy(float)[fi[r]], np.maximum(p["clock"].to_numpy(float)[fi[r]] - 4, 0)
        diff, yl = X[r, c["diff"]], X[r, c["yl100"]]
        kick_yl = np.array([starts.get(s_, starts["overall"]) for s_ in p["season"].to_numpy()[fi[r]]], float)
        theirs = np.zeros(len(r), bool)
        up3[r] = 1 - model.predict_proba(made_up(X, r, theirs, -(diff + 3), q, clock, 1, 10, kick_yl, ep_model))[:, 1]
        spot = np.minimum(100 - yl - 7, 80)
        miss[r] = 1 - model.predict_proba(made_up(X, r, theirs, -diff, q, clock, 1, np.minimum(10, spot), spot, ep_model))[:, 1]
    return up3, miss


RE_FROM = re.compile(r"kicks -?\d+ yards? from ([A-Z]{2,4}) \d+")


def kickoffs(p: pd.DataFrame, ok: np.ndarray, X: np.ndarray, wp: np.ndarray, games: pd.DataFrame, model, ep_model,
             starts: dict) -> pd.DataFrame:
    """Every kickoff's change in the receiving team's chance to win, against a first down at the season's average start.
    A return touchdown is measured from the kickoff that follows it. Onside kicks, free kicks after a safety, and
    kicks that end a half are left out."""
    fi = np.flatnonzero(ok)
    r_of = np.cumsum(ok) - 1
    ev, off = p["event_id"].astype(str).to_numpy(), p["off"].astype(str).to_numpy()
    home = p["home_id"].astype(str).to_numpy()
    q, clock = p["q"].to_numpy(float), p["clock"].to_numpy(float)
    hs, as_ = p["hs_c"].to_numpy(float), p["as_c"].to_numpy(float)
    season, text = p["season"].to_numpy(), p["text"].fillna("").astype(str).to_numpy()
    g = games.assign(event_id=games["event_id"].astype(str)).drop_duplicates("event_id").set_index("event_id")
    abbr = pd.Series(ev).map(g["home_abbr"]).map(lambda a: winprob.ABBR_ALIAS.get(a, a)).to_numpy()
    away = pd.Series(ev).map(g["away_id"].astype(str)).to_numpy()
    kick = np.array([bool(RE_KICK.search(t)) and "No Play" not in t for t in text])
    rows = []
    for k in np.flatnonzero(kick):
        m = RE_FROM.search(text[k])
        if not m or np.isnan(q[k]) or np.isnan(clock[k]):
            continue
        j = k + 1
        while j < len(p) and ev[j] == ev[k] and not ok[j] and not kick[j]:
            j += 1
        if j >= len(p) or ev[j] != ev[k] or (q[j] > 2) != (q[k] > 2) or (q[j] > 4) != (q[k] > 4):
            continue
        recv_home = winprob.ABBR_ALIAS.get(m.group(1), m.group(1)) != abbr[k]
        first = k == 0 or ev[k - 1] != ev[k]
        d0 = 0.0 if first else hs[k - 1] - as_[k - 1]      # home team's lead before the kick, and before the next one
        d1 = hs[j - 1] - as_[j - 1]
        if ok[j]:
            d0 = d1          # the kick didn't score, so a change here is a try the text logged late
        # rows of X to carry timeouts over from: the next snap, or after a return touchdown the snap before the kick
        r = r_of[j] if ok[j] else r_of[k]
        if r < 0 or ev[fi[r]] != ev[k] or (not ok[j] and abs(d1 - d0) < 6):
            continue
        rows.append((k, j, r, recv_home, d0, d1, ok[j]))
    cols = ["event_id", "i", "recv", "lev", "d"]
    if not rows:
        return pd.DataFrame(columns=cols)
    K = pd.DataFrame(rows, columns=["k", "j", "r", "recv_home", "d0", "d1", "snap"])
    k, j, r, rh = K["k"].to_numpy(), K["j"].to_numpy(), K["r"].to_numpy(), K["recv_home"].to_numpy(bool)
    own = (off[fi[r]] == home[fi[r]]) == rh            # is the receiving team on offense in row r?
    start = np.array([starts.get(s_, starts["overall"]) for s_ in season[k]], float)
    sg = np.where(rh, 1.0, -1.0)
    Z = made_up(X, r, own, sg * K["d0"].to_numpy(), q[k], clock[k], 1, 10, start, ep_model)
    before = model.predict_proba(Z)[:, 1]
    after = np.where(own, wp[r], 1 - wp[r])
    td = ~K["snap"].to_numpy(bool)
    if td.any():                                       # the scoring team is up seven and kicks off
        lead = K["d1"].to_numpy()[td] - K["d0"].to_numpy()[td]
        by_home = lead > 0
        h = K["d0"].to_numpy()[td] + np.where(by_home, 7, -7)
        own2 = (off[fi[r[td]]] == home[fi[r[td]]]) != by_home
        Y = made_up(X, r[td], own2, np.where(by_home, -h, h), q[j[td]], clock[j[td]], 1, 10, start[td], ep_model)
        w = model.predict_proba(Y)[:, 1]
        after[td] = np.where(by_home == rh[td], 1 - w, w)
    return pd.DataFrame({"event_id": ev[k], "i": p["i"].to_numpy()[k], "recv": np.where(rh, home[k], away[k]),
                         "lev": leverage(Z, model), "d": after - before})
