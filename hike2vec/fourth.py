"""4th downs: the chance to win after going for it, kicking a field goal, and punting. NFL only.

Each choice is priced by what usually comes next and the win probability model's number for it (winprob.py):

* Go: the chance of a first down from that distance and spot (``conv``), then five equally likely spots past the
  sticks (``extra``), a touchdown when that's past the goal line. A failed try gives the other team the ball there.
* Field goal: the chance of a make from that distance (``fg``). A make kicks off, and a miss gives the other team the
  ball where it was kicked, or at its 20.
* Punt: the other team's average start after a punt from there (``punt``).

The rates come from the last five seasons (``fit``) and travel in live_model.json as "fourth", next to the models the
browser runs. docs/assets/js/fourth.js does the same math on the game page, and tests/test_fourth.py keeps the two the same.
Win probability here uses the game's real pregame forecast. WPA prices 4th downs on its own (swings.fourth_down), as if
the teams were even.

A choice matters when it's TOSS_UP or more better than the other: 2 points of win probability. ``season`` adds
up what each team gave up on those plays. research/fourth_down.md has the tests.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import epa, winprob

SEASONS = 5                 # how many seasons the rates come from
TOSS_UP = 0.02              # a smaller gap between the choices is a toss-up
FG_MAX, PUNT_MIN = 45, 33   # yards from the end zone: no field goal from farther out, and no punt from closer
SECS = {"go": 6, "fg": 5, "punt": 8}      # what each play takes off the clock
START = 70.0                # yards to go after a kickoff, when a fit has too few to tell


def snaps(P: pd.DataFrame, games: pd.DataFrame, pre: pd.Series | None) -> pd.DataFrame:
    """Every graded snap with the win probability model's INPUTS, what happened, and the next snap in the half (``n_``
    columns). ``P`` is the play table after epa.prepare and epa.add_epa, ``pre`` maps event_id to the home team's forecast margin."""
    F = winprob.frame(P, games, pre)
    p = P.sort_values(["event_id", "i"])
    ok = (p["down"].between(1, 4) & p["yl100"].between(1, 99) & p["togo"].gt(0) & p["off"].notna()
          & (p["kind"] != "other") & p["q"].notna() & p["clock"].notna() & p["ep"].notna())
    p = p[ok].reset_index(drop=True)
    if len(p) != len(F):
        raise ValueError("win probability frame doesn't line up with the play table")
    F = F.reset_index(drop=True).assign(i=p["i"], off=p["off"].astype(str), half=p["half"], clock=p["clock"].astype(float), kind=p["kind"].astype(str),
                                        pts=p["pts_off"].astype(float), text=p["text"].fillna("").astype(str))
    n = F.shift(-1)
    same = (n["event_id"] == F["event_id"]) & (n["half"] == F["half"])
    F["n_own"], F["n_down"], F["n_yl"] = same & (n["off"] == F["off"]), n["down"].where(same), n["yl100"].where(same)
    return F


def choices(F: pd.DataFrame) -> pd.DataFrame:
    """The 4th downs in regulation that a team made a choice on, with ``did``: go, fg, or punt. Fakes count as going.
    Kneel-downs, spikes, and plays wiped out by a penalty don't count."""
    d = F[(F["down"] == 4) & (F["q"] <= 4)]
    low = d["text"].str.lower()
    did = np.where(d["kind"].isin(["pass", "rush"]), "go", np.where(low.str.contains("field goal"), "fg",
                   np.where(low.str.contains(r"\bpunts\b|punt is blocked|blocked punt"), "punt", "")))
    d = d.assign(did=did, low=low)
    return d[(d["did"] != "") & ~low.str.contains("no play|kneels|spiked")]


# ------------------------------------------------------------------ the rates
def _conv_x(togo, yl) -> np.ndarray:
    togo = np.clip(np.asarray(togo, float), 1, 30)
    return np.column_stack([np.log(togo), togo == 1, np.asarray(yl, float) / 100])


def _fg_x(yl) -> np.ndarray:
    z = (np.asarray(yl, float) + 18 - 40) / 10
    return np.column_stack([z, z ** 2])


def fit(F: pd.DataFrame) -> dict:
    """The rates from ``snaps``: ``conv`` and ``fg`` are logistic (intercept, then the coefficients of ``_conv_x`` and
    ``_fg_x``), ``extra`` is five spots past the sticks for 4th and 1 and for longer, ``punt`` is a cubic in (yards - 50) / 10,
    and ``start`` is where drives begin after a kickoff."""
    from sklearn.linear_model import LogisticRegression
    d = choices(F)
    go = d[d["did"] == "go"]
    made = (go["n_own"] & (go["n_down"] == 1)) | (go["pts"] >= 6)
    logit = lambda X, y: (lambda m: [round(float(v), 4) for v in (m.intercept_[0], *m.coef_[0])])(LogisticRegression(C=100, max_iter=1000).fit(X, y))      # noqa: E731
    k = d[d["did"] == "fg"]
    good = k["low"].str.contains("field goal is good|yd field goal") & ~k["low"].str.contains("no good")
    won = go[made & (go["yl100"] > go["togo"])]
    past = np.where(won["pts"] >= 6, won["yl100"], won["yl100"] - won["n_yl"]) - won["togo"]
    one = (won["togo"] == 1).to_numpy()
    u = d[(d["did"] == "punt") & ~d["n_own"] & d["n_yl"].notna()]
    # the kickoff rules keep changing, so only the latest season with enough kickoffs counts
    first = F[(F["down"] == 1) & (F["event_id"] == F["event_id"].shift()) & F["pts"].shift().abs().between(3, 8) & (F["half"] == F["half"].shift())]
    n = first.groupby("season")["yl100"].agg(["size", "mean"]).query("size >= 200")
    return {"seasons": [int(F["season"].min()), int(F["season"].max())], "conv": logit(_conv_x(go["togo"], go["yl100"]), made),
            "extra": [[round(float(v)) for v in np.percentile(np.maximum(past[m], 0), [10, 30, 50, 70, 90])] for m in (one, ~one)],
            "fg": logit(_fg_x(k["yl100"]), good),
            "punt": [round(float(v), 3) for v in np.polyfit((u["yl100"] - 50) / 10, u["n_yl"], 3)[::-1]],
            "start": round(float(n["mean"].iloc[-1]), 1) if len(n) else START}


# ------------------------------------------------------------------ the prices
def _wp(model, ep_model, d: pd.DataFrame, own: bool, diff, secs: int, togo, yl) -> np.ndarray:
    """The chance to win for the team facing the 4th downs ``d``, when the next snap is a first down for it (``own``) or for
    the other team, with that team up ``diff``, ``togo`` and ``yl`` yards away, and ``secs`` off the clock."""
    q, clock = d["q"].to_numpy(float), d["clock"].to_numpy(float) - secs
    sign, diff = (1 if own else -1), np.asarray(diff, float)
    togo, yl = (np.asarray(v, float) * np.ones(len(d)) for v in (togo, yl))
    recv2 = np.where(q <= 2, d["recv2"].to_numpy(float) if own else 1 - d["recv2"].to_numpy(float), 0)
    # time runs out on the first half: the second half's kickoff comes next, and one team is due to get it
    half = (q == 2) & (clock <= 0)
    if half.any():
        d2 = d[half].assign(q=3.0, clock=900.0)
        ours = d2["recv2"].to_numpy() == 1
        lead = sign * diff[half]                 # the 4th-down team's lead
        a, b = (_wp(model, ep_model, d2, o, lead if o else -lead, 0, 10, d.attrs["start"]) for o in (True, False))
        at_half = np.where(ours, a, b)
    roll = (clock <= 0) & np.isin(q, [1, 3])
    q, clock = np.where(roll, q + 1, q), np.where(roll, 900.0, np.maximum(clock, 0))
    gsec, hsec = winprob.game_secs(q, clock), epa.half_secs(q, clock)
    X = pd.DataFrame({"diff": diff, "pre": sign * d["pre"].to_numpy(float), "diff_time": winprob.diff_time(diff, gsec, 0),
                      "ep": ep_model.predict(epa._X(np.ones(len(d)), togo, yl, hsec)), "gsec": gsec, "hsec": hsec, "down": 1.0,
                      "togo": np.clip(togo, 1, 30), "yl100": yl, "to_pos": d["to_pos" if own else "to_def"].to_numpy(float),
                      "to_def": d["to_def" if own else "to_pos"].to_numpy(float), "home": d["home"].to_numpy(float) if own else 1 - d["home"].to_numpy(float),
                      "recv2": recv2, "ot": 0.0, "sr": sign * d["sr"].to_numpy(float)})
    p = model.predict_proba(X[winprob.INPUTS].to_numpy(float))[:, 1]
    p = np.where((q == 4) & (clock <= 0), np.where(diff > 0, 1.0, np.where(diff < 0, 0.0, 0.5)), p)      # the game's over
    p = p if own else 1 - p
    if half.any():
        p[half] = at_half
    return p


def price(d: pd.DataFrame, rates: dict, model, ep_model) -> pd.DataFrame:
    """For every 4th down in ``d`` (the model's INPUTS, q, and clock): p_go and p_fg, the chance a try works, and go, fg, and
    punt, the chance to win with each choice. A kick that isn't realistic from there is NaN."""
    d = d.reset_index(drop=True)
    d.attrs["start"] = rates["start"]
    logistic = lambda c, X: 1 / (1 + np.exp(-(c[0] + X @ np.array(c[1:]))))      # noqa: E731
    togo, yl, diff = d["togo"].to_numpy(float), d["yl100"].to_numpy(float), d["diff"].to_numpy(float)
    wp = lambda own, lead, secs, tg, y: _wp(model, ep_model, d, own, lead, secs, tg, y)      # noqa: E731
    theirs = lambda lead, secs, y: wp(False, lead, secs, np.minimum(10, y), y)      # noqa: E731
    p_go, p_fg = logistic(rates["conv"], _conv_x(togo, yl)), logistic(rates["fg"], _fg_x(yl))
    td = theirs(-(diff + 7), SECS["go"], np.full(len(d), rates["start"]))
    won = 0.0
    for a, b in zip(*rates["extra"]):
        at = yl - togo - np.where(togo == 1, a, b)
        spot = np.maximum(at, 1)
        won = won + np.where(at <= 0, td, wp(True, diff, SECS["go"], np.minimum(10, spot), spot)) / 5
    go = p_go * won + (1 - p_go) * theirs(-diff, SECS["go"], 100 - yl)
    spot = np.minimum(100 - yl - 7, 80)
    fg = p_fg * theirs(-(diff + 3), SECS["fg"], np.full(len(d), rates["start"])) + (1 - p_fg) * theirs(-diff, SECS["fg"], spot)
    z = (yl - 50) / 10
    punt = theirs(-diff, SECS["punt"], np.clip(sum(c * z ** k for k, c in enumerate(rates["punt"])), 40, 95))
    return pd.DataFrame({"p_go": p_go, "p_fg": p_fg, "go": go, "fg": np.where(yl <= FG_MAX, fg, np.nan),
                         "punt": np.where(yl >= PUNT_MIN, punt, np.nan)}, index=d.index)


def call(d: pd.DataFrame) -> pd.DataFrame:
    """Adds ``boost``, going for it minus the better kick, and ``cost``, what the team's choice (``did``) gave up when it wasn't a
    toss-up. The choice is go or kick: which kick isn't judged."""
    boost = d["go"] - d[["fg", "punt"]].max(axis=1)
    wrong = np.where(d["did"] == "go", -boost, boost)
    return d.assign(boost=boost, cost=np.where(wrong >= TOSS_UP, wrong, 0.0))


def rates() -> dict | None:
    """The fitted rates in live_model.json, or None before the first fit."""
    return json.loads(winprob.LIVE_PATH.read_text()).get("fourth") if winprob.LIVE_PATH.exists() else None


def season(P: pd.DataFrame, games: pd.DataFrame, pre: pd.Series) -> dict[str, dict]:
    """Each team's 4th downs in the games of ``pre`` (event_id to the home team's forecast margin): ``n`` choices, ``cost`` in
    wins (``call``), ``should``, how many called for going by TOSS_UP or more, and ``went``, how many of those it went for."""
    r, model, ep_model = rates(), winprob.load(), epa.load_model()
    P = P[P["event_id"].isin(pre.index)]
    if r is None or model is None or ep_model is None or not len(P):
        return {}
    d = choices(snaps(P, games, pre)).reset_index(drop=True)
    d = call(pd.concat([d, price(d, r, model, ep_model)], axis=1))
    d["should"] = d["boost"] >= TOSS_UP
    d["went"] = d["should"] & (d["did"] == "go")
    t = d.groupby("off").agg(n=("did", "size"), cost=("cost", "sum"), should=("should", "sum"), went=("went", "sum"))
    return {k: {"n": int(v.n), "cost": round(float(v.cost), 3), "should": int(v.should), "went": int(v.went)} for k, v in t.iterrows()}
