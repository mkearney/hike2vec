"""Quarterback win probability added (qbWPA): credit or blame for the quarterback on the plays he controls. NFL only.

Every play with a down changes the offense's chance to win. The change is the win probability before the next snap
(or the final result, after a game's last play) minus the win probability before this one. When the other team has
the ball next, its chance is flipped to the offense's side. Kickoffs and tries have no down, so a touchdown's change
runs through the extra point and the kickoff that follow it.

The quarterback gets a share of that change, set by the kind of play (``WEIGHTS``):

    qbWPA_i = w_i * (WP_after_i - WP_before_i)

Passes, scrambles, and designed quarterback runs count in full. Sacks count at ``WEIGHTS["sack"]``, since the line
shares the blame; a sack fumble counts the same unless ``WEIGHTS["sack_fumble"]`` says otherwise. Handoffs, kneels,
spikes, and the last snap before halftime count zero. (Win probability jumps at the half for reasons that have nothing
to do with the play: about -1.3 points on average.)

Penalties follow the play they wipe out. A defensive foul that wipes out a dropback or quarterback run (pass
interference, roughing the passer, defensive holding) counts in full, because the quarterback drew it and the change
in win probability is real. So does the quarterback's own foul. A teammate's foul (holding, offensive pass
interference) and offsetting fouls count zero, as do dead-ball fouls before the snap (false starts, delay of game,
encroachment). A penalty that's declined, or added on after a play that stands, leaves the play as it was.

A quarterback's totals add up qbWPA over his qualifying plays (weight above zero), and his rate divides that by the
number of those plays. Win probability runs 0 to 1, so +0.15 means 15 percentage points of one game; ``summarize``
also reports both numbers times 100 (points).

Win probability comes from the fitted in-game model (winprob.py), so a season's numbers are in-sample, the way public
WPA usually is. The pregame forecast it needs is the season-ahead backtest's blend for past seasons, the stored
pre-kickoff forecast this season, and the closing line where neither exists (``pregame_margins``).
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from . import parse, qb, winprob
from .config import RAW

# Share of each play's win probability change that goes to the quarterback. Plays with weight 0 aren't in his totals
# or his play count.
WEIGHTS = {
    "pass": 1.0,          # completions, incompletions, interceptions (and intentional grounding, a pass play)
    "sack": 0.75,         # alpha: the quarterback's share; the line has the rest
    "sack_fumble": 0.75,  # a sack where the defense recovers the fumble; 1.0 charges ball security in full
    "scramble": 1.0,      # scramble fumbles too
    "run": 1.0,           # designed quarterback runs and option keepers
    "aborted": 1.0,       # a fumbled snap the quarterback was taking
    "def_penalty": 1.0,   # a defensive foul that wipes out his dropback or run
    "qb_penalty": 1.0,    # his own foul that wipes out the play (an illegal forward pass)
    "off_penalty": 0.0,   # a teammate's foul that wipes out the play
    "offsetting": 0.0,
    "presnap": 0.0,       # dead-ball fouls before the snap: no quarterback action
    "kneel": 0.0,
    "spike": 0.0,
    "half_end": 0.0,      # the last snap before halftime
    "other": 0.0,         # handoffs, special teams, plays with no quarterback
}

RE_PENALTY = re.compile(r"penalty on ([A-Z]{2,4})(?:-([^,]+))?,\s*([^,.]+)", re.I)
RE_RECOVERED = re.compile(r"recovered by ([A-Z]{2,4})-", re.I)
DROPBACK = ("pass", "sacked", "scrambles", "spiked")     # parse.RE_ACTOR's verbs for a dropback
# fouls only a defense commits, for the rare penalty whose team abbreviation matches neither side
DEF_FOULS = re.compile(r"^(defensive|roughing the passer|neutral zone|encroachment|illegal contact)", re.I)


def _side(team: str, off: str | None, de: str | None, foul: str) -> str:
    t = winprob.ABBR_ALIAS.get(team.upper(), team.upper())
    if off and t == off:
        return "off"
    if de and t == de:
        return "def"
    return "def" if DEF_FOULS.match(foul.strip()) else "off"


def penalty(text: str, off: str | None, de: str | None) -> tuple[str | None, str | None, str | None]:
    """For a play wiped out by a penalty: (what the quarterback did, the play type, the name of the player who acted).

    The action is "dropback", "run", or None when the text has no play before the flag (a dead-ball foul). The type
    is one of the penalty keys in ``WEIGHTS`` ("def_penalty", "qb_penalty", "off_penalty", "offsetting", "presnap"),
    or None when every foul was declined (the play stands). ``off`` and ``de`` are the two teams' abbreviations."""
    text = text or ""
    hits = list(RE_PENALTY.finditer(text))
    if not hits:
        return None, None, None
    pre = text[:hits[0].start()]
    if "REVERSED." in pre:
        pre = pre.split("REVERSED.", 1)[-1]
    body = parse.LEAD.sub("", parse.NOISE.sub("", parse.LEAD.sub("", pre))).strip()
    m = parse.RE_ACTOR.match(body)
    actor = m.group(1) if m else None
    action = None if not m else "dropback" if m.group(2) in DROPBACK else "run"
    fouls = []
    for k, h in enumerate(hits):
        seg = text[h.start():hits[k + 1].start() if k + 1 < len(hits) else len(text)].lower()
        if "declined" in seg or "superseded" in seg:
            continue
        if "offsetting" in seg:
            return action, "offsetting", actor
        fouls.append((_side(h.group(1), off, de, h.group(3)), (h.group(2) or "").strip()))
    if not fouls:
        return action, None, actor
    if action is None:
        return None, "presnap", None
    sides = {s for s, _ in fouls}
    if sides == {"def"}:
        return action, "def_penalty", actor
    if sides == {"off"}:
        own = actor is not None and all(p and parse.text_key(p) == parse.text_key(actor) for _, p in fouls)
        return action, "qb_penalty" if own else "off_penalty", actor
    return action, "offsetting", actor     # one foul on each side, both enforced


def lost_fumble(text: str, off: str | None, de: str | None) -> bool:
    """True when the play's last fumble recovery went to the defense."""
    rec = RE_RECOVERED.findall(text or "")
    return bool(rec) and _side(rec[-1], off, de, "") == "def"


def classify(P: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    """The quarterback and play type of every play: columns ``qb_id`` (missing when no quarterback acted) and
    ``qb_type`` (a key of ``WEIGHTS``), on ``P``'s index."""
    g = games.set_index("event_id")
    off = P["off"].astype(object).to_numpy()
    home = P["event_id"].map(g["home_id"]).astype(object).to_numpy()
    abbr_h = P["event_id"].map(g["home_abbr"]).map(lambda a: winprob.ABBR_ALIAS.get(a, a))
    abbr_a = P["event_id"].map(g["away_abbr"]).map(lambda a: winprob.ABBR_ALIAS.get(a, a))
    off_abbr = np.where(off == home, abbr_h, abbr_a)
    def_abbr = np.where(off == home, abbr_a, abbr_h)

    kind = P["kind"].astype(object).to_numpy()
    flag = lambda c: P[c].fillna(False).astype(bool).to_numpy() if c in P else np.zeros(len(P), bool)  # noqa: E731
    passer = P["passer_id"].astype(object).where(P["passer_id"].notna(), None).to_numpy()
    rusher = P["rusher_id"].astype(object).where(P["rusher_id"].notna(), None).to_numpy()
    text = P["text"].fillna("").to_numpy()

    # quarterbacks: anyone with enough career dropbacks here (a running back's trick pass doesn't make him one)
    career = P.loc[(P["kind"] == "pass") & P["passer_id"].notna(), "passer_id"].value_counts()
    qbs = set(career[career >= qb.MIN_QB_DROPBACKS].index)
    # names in the text -> athlete id, within a team's game, for plays the parser didn't tag (penalties)
    ids = {}
    for name_c, id_c in (("rusher", "rusher_id"), ("passer", "passer_id")):
        d = P.loc[P[id_c].notna(), ["event_id", "off", name_c, id_c]].drop_duplicates(["event_id", "off", name_c])
        ids.update({(e, o, n): a for e, o, n, a in d.itertuples(index=False)})

    qb_id = np.full(len(P), None, dtype=object)
    typ = np.full(len(P), "other", dtype=object)
    sack, scr = flag("sack"), flag("scramble")
    kneel, spike, no_play = flag("kneel"), flag("spike"), flag("no_play")
    ev = P["event_id"].to_numpy()
    for j in range(len(P)):
        if kneel[j]:
            typ[j], qb_id[j] = "kneel", passer[j] or rusher[j]
            continue
        if spike[j]:
            typ[j], qb_id[j] = "spike", passer[j] or rusher[j]
            continue
        if no_play[j] or kind[j] == "penalty":
            action, t, actor = penalty(text[j], off_abbr[j], def_abbr[j])
            if t is not None:
                who = passer[j] or rusher[j] or ids.get((ev[j], off[j], actor))
                if t == "presnap":
                    typ[j] = t
                elif who in qbs or (action == "dropback" and who is not None):
                    typ[j], qb_id[j] = t, who
                continue
        if kind[j] == "pass" and passer[j] is not None:
            qb_id[j] = passer[j]
            if sack[j]:
                typ[j] = "sack_fumble" if "fumble" in text[j].lower() and lost_fumble(text[j], off_abbr[j], def_abbr[j]) \
                    else "sack"
            else:
                typ[j] = "scramble" if scr[j] else "pass"
        elif kind[j] == "rush" and rusher[j] in qbs:
            qb_id[j] = rusher[j]
            typ[j] = "aborted" if "(Aborted)" in text[j] else "run"
    return pd.DataFrame({"qb_id": pd.array(qb_id, dtype="string"), "qb_type": typ}, index=P.index)


def pregame_margins(games: pd.DataFrame) -> pd.Series:
    """Pregame predicted margin (home team's view) for every game in ``games``: the season-ahead backtest's blend,
    else the stored forecast made before kickoff, else the closing spread (ours, then the cached nflverse schedule's,
    which covers 2009-2011), else 0. A missing forecast matters: a game's changes add up to its result minus the
    chance before kickoff, so grading a favorite from 50 percent hands its quarterback the win as credit."""
    from .pipeline import FORECASTS
    ids = games["event_id"].astype(str)
    out = pd.Series(np.nan, index=ids.to_numpy())
    try:
        bt = winprob.pregame_margins()
        out = out.fillna(pd.Series(bt.reindex(out.index).to_numpy(), index=out.index))
    except FileNotFoundError:
        pass
    if FORECASTS.exists():
        st = pd.read_parquet(FORECASTS).drop_duplicates("event_id", keep="last")
        st["event_id"] = st["event_id"].astype(str)
        st = st.set_index("event_id")
        kick = pd.to_datetime(games.set_index(ids)["date"], utc=True, errors="coerce")
        made = pd.to_datetime(st["made"], utc=True, errors="coerce").reindex(out.index)
        ok = (made < kick.reindex(out.index)).to_numpy()
        out = out.fillna(st["pred"].reindex(out.index).where(ok))
    if "home_line" in games:
        out = out.fillna(pd.Series(-games["home_line"].to_numpy(float), index=out.index))
    sched = RAW / "nflverse" / "games.csv"        # roster.py's cached schedule: closing lines back to 1999
    if out.isna().any() and sched.exists():
        s = pd.read_csv(sched, usecols=["espn", "spread_line"]).dropna()
        s = pd.Series(s["spread_line"].to_numpy(float), index=s["espn"].astype("int64").astype(str))
        out = out.fillna(s[~s.index.duplicated()].reindex(out.index))
    return out.fillna(0.0)


def win_probability(P: pd.DataFrame, games: pd.DataFrame, pre: pd.Series | None = None, model=None) -> pd.DataFrame:
    """Win probability before and after every play with a down, from the offense's view. ``P`` is the play table
    after epa.prepare and epa.add_epa. Returns event_id, i, off, q, wp, wp_after, dwp and half_end, in play order."""
    model = model or winprob.load()
    if model is None:
        raise FileNotFoundError("no fitted win probability model (run the pipeline's train step)")
    pre = pregame_margins(games) if pre is None else pre
    F = winprob.frame(P, games, pre)
    p = P.sort_values(["event_id", "i"]).reset_index(drop=True)
    ok = (p["down"].between(1, 4) & p["yl100"].between(1, 99) & p["togo"].gt(0) & p["off"].notna()
          & (p["kind"] != "other") & p["q"].notna() & p["clock"].notna() & p["ep"].notna()).to_numpy()
    if ok.sum() != len(F) or not (F["event_id"].to_numpy() == p.loc[ok, "event_id"].to_numpy()).all():
        raise ValueError("win probability frame doesn't line up with the play table")
    out = pd.DataFrame({"event_id": F["event_id"].to_numpy(), "i": p.loc[ok, "i"].to_numpy(),
                        "off": p.loc[ok, "off"].astype(str).to_numpy(), "q": F["q"].to_numpy()})
    out["wp"] = model.predict_proba(F[winprob.FEATURES].to_numpy(float))[:, 1] if len(F) else []
    out["wp_after"], out["half_end"] = after(out["event_id"], out["off"], out["q"], out["wp"], F["won"])
    out["dwp"] = out["wp_after"] - out["wp"]
    return out


def after(event_id, off, q, wp, won) -> tuple[np.ndarray, np.ndarray]:
    """Win probability after each play, from its offense's view: the next play's (flipped when the other team has
    the ball), or the result after the game's last play (0.5 for a tie). Also flags the last play before halftime."""
    ev, off, q = np.asarray(event_id), np.asarray(off, dtype=object), np.asarray(q, float)
    wp, won = np.asarray(wp, float), np.asarray(won, float)
    n = len(ev)
    same = np.zeros(n, bool)
    same[:-1] = ev[:-1] == ev[1:]
    nxt = np.append(wp[1:], np.nan)
    flip = np.append(off[1:] != off[:-1], False)
    out = np.where(same, np.where(flip, 1 - nxt, nxt), np.where(np.isnan(won), 0.5, won))
    half_end = same & (q <= 2) & (np.append(q[1:], 0) >= 3)
    return out, half_end


def plays(P: pd.DataFrame, games: pd.DataFrame, pre: pd.Series | None = None, model=None,
          weights: dict[str, float] | None = None) -> pd.DataFrame:
    """One row per play with a down: the win probability change, the quarterback, the play type, its weight, and
    qbWPA (weight times the change)."""
    w = {**WEIGHTS, **(weights or {})}
    W = win_probability(P, games, pre, model)
    c = classify(P, games)
    c = pd.concat([P[["event_id", "i", "season"]], c], axis=1)
    W = W.merge(c, on=["event_id", "i"], how="left", validate="one_to_one")
    W.loc[W["half_end"], "qb_type"] = "half_end"
    W["w"] = W["qb_type"].map(w).fillna(0.0)
    W.loc[W["qb_id"].isna(), "w"] = 0.0
    W["qbwpa"] = W["w"] * W["dwp"]
    return W


def summarize(q: pd.DataFrame, by=("qb_id",)) -> pd.DataFrame:
    """Totals and rates over each group's qualifying plays (weight above zero): ``plays``, ``qbwpa`` (the sum),
    ``per_play`` (the sum over plays), both also times 100 (``qbwpa_pts``, ``per_play_pts``), and play counts by
    type. ``by`` is any columns of ``plays``' output, such as ("qb_id",), ("qb_id", "season") or ("qb_id", "event_id")."""
    by = list(by)
    a = q[q["w"] > 0]
    pen = a["qb_type"].isin(["def_penalty", "qb_penalty"])
    a = a.assign(_db=a["qb_type"].isin(["pass", "sack", "sack_fumble", "scramble"]),
                 _sk=a["qb_type"].isin(["sack", "sack_fumble"]), _run=a["qb_type"].isin(["run", "aborted"]), _pen=pen)
    out = a.groupby(by).agg(games=("event_id", "nunique"), plays=("qbwpa", "size"), qbwpa=("qbwpa", "sum"),
                            dropbacks=("_db", "sum"), sacks=("_sk", "sum"), runs=("_run", "sum"),
                            penalties=("_pen", "sum")).reset_index()
    if "event_id" in by:
        out = out.drop(columns="games")
    out["per_play"] = out["qbwpa"] / out["plays"]
    out["qbwpa_pts"] = 100 * out["qbwpa"]
    out["per_play_pts"] = 100 * out["per_play"]
    return out
