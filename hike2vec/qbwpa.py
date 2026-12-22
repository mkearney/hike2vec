"""Quarterback win probability added (qbWPA): credit or blame for the quarterback on the plays he controls. NFL only.

Every play with a down changes the offense's chance to win. The change is the win probability right after the play
minus the win probability before it, measured so that only the play moves it (``after_states``). After is usually the
next snap, flipped to the offense's side when the other team has it, with timeouts as they stood before the play.
After a score, it's the receiving team's first down at the average kickoff spot, so tries, returns, and onside kicks
don't count. On 4th down, before is the chance of going for it (``fourth_down``), so the coach's choice to go doesn't
count either. The last snap before halftime or overtime, and any play with an ungraded play behind it, count zero.

The quarterback gets a share of that change, set by the kind of play (``WEIGHTS``):

    qbWPA_i = w_i * (WP_after_i - WP_before_i)

Passes, scrambles, and designed quarterback runs count in full. Sacks count at ``WEIGHTS["sack"]``, since the line
shares the blame; a sack fumble counts the same unless ``WEIGHTS["sack_fumble"]`` says otherwise. Handoffs, kneels,
and spikes count zero.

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
pre-kickoff forecast this season, and the closing line where neither exists (``pregame_margins``). Callers should
take out the part that comes from the two starting quarterbacks (``qb_term``), so a quarterback isn't graded against
his own rating.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from . import epa, parse, qb, winprob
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
    "def_penalty": 1.0,   # pass interference or roughing the passer that wipes out his dropback or run
    "def_penalty_other": 1.0,  # any other defensive foul that wipes it out (holding, offside, illegal contact)
    "qb_penalty": 1.0,    # his own foul that wipes out the play (an illegal forward pass)
    "off_penalty": 0.0,   # a teammate's foul that wipes out the play
    "offsetting": 0.0,
    "presnap": 0.0,       # dead-ball fouls before the snap: no quarterback action
    "kneel": 0.0,
    "spike": 0.0,
    "half_end": 0.0,      # the last snap before halftime
    "period_end": 0.0,    # the last snap of regulation before overtime
    "gap": 0.0,           # an ungraded play sits between this one and the next snap
    "other": 0.0,         # handoffs, special teams, plays with no quarterback
}

# First season graded. 2008's play text names the passer on only about 60 percent of dropbacks (99 percent from 2009).
FIRST_SEASON = 2009

RE_PENALTY = re.compile(r"penalty on ([A-Z]{2,4})(?:-([^,]+))?,\s*([^,.]+)", re.I)
RE_KICK = re.compile(r"\bkicks\b")                       # kickoffs and free kicks: "J.Tucker kicks 65 yards from BLT 35"
RE_TRY = re.compile(r"extra point|two-point|conversion", re.I)
RE_XP_MISS = re.compile(r"extra point is (?:no good|blocked)", re.I)
RE_RECOVERED = re.compile(r"recovered by ([A-Z]{2,4})-", re.I)
DROPBACK = ("pass", "sacked", "scrambles", "spiked")     # parse.RE_ACTOR's verbs for a dropback
# the defensive fouls a throw draws; other defensive fouls (holding, offside, illegal contact) are "def_penalty_other"
DREW = re.compile(r"pass interference|roughing the passer", re.I)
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
    is one of the penalty keys in ``WEIGHTS`` ("def_penalty", "def_penalty_other", "qb_penalty", "off_penalty",
    "offsetting", "presnap"),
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
        fouls.append((_side(h.group(1), off, de, h.group(3)), (h.group(2) or "").strip(), h.group(3)))
    if not fouls:
        return action, None, actor
    if action is None:
        return None, "presnap", None
    sides = {s for s, _, _ in fouls}
    if sides == {"def"}:
        return action, "def_penalty" if any(DREW.search(f) for _, _, f in fouls) else "def_penalty_other", actor
    if sides == {"off"}:
        own = actor is not None and all(p and parse.text_key(p) == parse.text_key(actor) for _, p, _ in fouls)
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


def qb_term(games: pd.DataFrame, qbp: pd.DataFrame, coef: dict | None = None) -> pd.Series:
    """The part of each game's pregame margin (home team's view) that comes from its two starting quarterbacks: the
    linear game model's weights on the gap in their ratings (``d_qb_val``) and in each starter's gap to his team's
    usual one (``d_qb_delta``). ``qbp`` is qb.pregame's table (event_id, team, qb_val, qb_delta). ``coef`` maps the
    linear model's input names to weights; by default, the live model's. Its weights stand in for every season's,
    including the closing lines used before 2012.

    Subtracting this from ``pregame_margins`` gives a forecast with the same quarterback on both sides. A game's
    changes add up to its result minus the chance before kickoff, so with the full forecast a quarterback is graded
    against an expectation that already counts his own rating, and a highly rated one is charged for it."""
    if coef is None:
        from .model import load_live
        lin = load_live()[0]["linear"]
        coef = dict(zip(lin.names(), lin.coef))
    q = qbp.assign(event_id=qbp["event_id"].astype(str), team=qbp["team"].astype(str)).drop_duplicates(["event_id", "team"])
    q = q.set_index(["event_id", "team"])
    ids = games["event_id"].astype(str)
    out = pd.Series(0.0, index=ids.to_numpy())
    for c, w in (("qb_val", coef.get("d_qb_val", 0.0)), ("qb_delta", coef.get("d_qb_delta", 0.0))):
        fill = qb.PRIOR if c == "qb_val" else 0.0
        h = q[c].reindex(pd.MultiIndex.from_arrays([ids, games["home_id"].astype(str)])).fillna(fill).to_numpy(float)
        a = q[c].reindex(pd.MultiIndex.from_arrays([ids, games["away_id"].astype(str)])).fillna(fill).to_numpy(float)
        out += w * (h - a)
    return out


def win_probability(P: pd.DataFrame, games: pd.DataFrame, pre: pd.Series | None = None, model=None,
                    ep_model=None) -> pd.DataFrame:
    """Win probability before and right after every play with a down, from the offense's view. ``P`` is the play
    table after epa.prepare and epa.add_epa. Returns event_id, i, off, q, wp, wp_after, dwp (the raw change),
    ``after_kind`` (how the after number was measured; see ``after_states``), and ``wp_go`` (on 4th downs, the chance
    if the team goes for it; see ``fourth_down``), in play order."""
    model = model or winprob.load()
    ep_model = ep_model or epa.load_model()
    if model is None or ep_model is None:
        raise FileNotFoundError("no fitted win probability or expected points model (run the pipeline's train step)")
    pre = pregame_margins(games) if pre is None else pre
    F = winprob.frame(P, games, pre)
    p = P.sort_values(["event_id", "i"]).reset_index(drop=True)
    ok = (p["down"].between(1, 4) & p["yl100"].between(1, 99) & p["togo"].gt(0) & p["off"].notna()
          & (p["kind"] != "other") & p["q"].notna() & p["clock"].notna() & p["ep"].notna()).to_numpy()
    if ok.sum() != len(F) or not (F["event_id"].to_numpy() == p.loc[ok, "event_id"].to_numpy()).all():
        raise ValueError("win probability frame doesn't line up with the play table")
    out = pd.DataFrame({"event_id": F["event_id"].to_numpy(), "i": p.loc[ok, "i"].to_numpy(),
                        "off": p.loc[ok, "off"].astype(str).to_numpy(), "q": F["q"].to_numpy()})
    if not len(F):
        return out.assign(wp=[], wp_after=[], dwp=[], after_kind=[], wp_go=[])
    X = F[winprob.INPUTS].to_numpy(float)
    out["wp"] = model.predict_proba(X)[:, 1]
    out["wp_after"], out["after_kind"], starts = after_states(p, ok, X, F["won"].to_numpy(float), model, ep_model)
    out["dwp"] = out["wp_after"] - out["wp"]
    out["wp_go"] = fourth_down(p, ok, X, model, ep_model, starts)
    return out


def after_states(p: pd.DataFrame, ok: np.ndarray, X: np.ndarray, won: np.ndarray, model, ep_model):
    """Win probability right after each graded play (``p[ok]``, features ``X``), from its offense's view, measured so
    that only the play itself moves it. Returns the numbers and how each was measured:

    * "next": the next snap, with each team's timeouts as they stood before the play, so a timeout called after the
      whistle doesn't count. The two offenses' success rates also stay as they were: a good play raises the model's
      opinion of a team, but that isn't something the play won. Flipped when the other team has the ball.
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
    c = {f: k for k, f in enumerate(winprob.INPUTS)}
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
    Xa[:, c["sr"]] = np.where(flip, -X[:, c["sr"]], X[:, c["sr"]])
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
    timeouts, success rates, and who gets the second-half kickoff carry over from row ``r``."""
    c = {f: k for k, f in enumerate(winprob.INPUTS)}
    q, clock = np.asarray(q, float), np.asarray(clock, float)
    gsec, hsec = winprob.game_secs(q, clock), epa.half_secs(q, clock)
    ot = (q >= 5).astype(float)
    down, togo, yl = (np.asarray(v, float) * np.ones(len(r)) for v in (down, togo, yl))
    Z = np.zeros((len(r), len(winprob.INPUTS)))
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
    Z[:, c["sr"]] = np.where(own, X[r, c["sr"]], -X[r, c["sr"]])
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
    c = {f: k for k, f in enumerate(winprob.INPUTS)}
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


def plays(P: pd.DataFrame, games: pd.DataFrame, pre: pd.Series | None = None, model=None,
          weights: dict[str, float] | None = None, ep_model=None) -> pd.DataFrame:
    """One row per play with a down: the win probability change, the quarterback, the play type, its weight, the
    starting point his change is measured from (``base``: the chance before the snap, or of going for it on 4th
    down), and qbWPA (weight times wp_after minus base)."""
    w = {**WEIGHTS, **(weights or {})}
    W = win_probability(P, games, pre, model, ep_model)
    c = classify(P, games)
    c = pd.concat([P[["event_id", "i", "season"]], c], axis=1)
    W = W.merge(c, on=["event_id", "i"], how="left", validate="one_to_one")
    cut = W["after_kind"].isin(["half_end", "period_end", "gap"])
    W.loc[cut, "qb_type"] = W.loc[cut, "after_kind"]
    W["w"] = W["qb_type"].map(w).fillna(0.0)
    W.loc[W["qb_id"].isna(), "w"] = 0.0
    # a quarterback's 4th-down play is measured from the chance of going for it, not from the punt-heavy average
    W["base"] = np.where(W["wp_go"].notna() & (W["w"] > 0), W["wp_go"], W["wp"])
    W["qbwpa"] = W["w"] * (W["wp_after"] - W["base"])
    return W


# Plays of league-average weight in the steadied rate (per_play_steady). Within a season, a quarterback's rate in one
# random half of his games correlates only 0.23 with the other half (about 280 plays each), so a rate needs about
# 1,000 plays before it's half signal and half noise. A full season (about 600 plays) is a bit under 40 percent signal.
# (It was 1,700 before the pregame forecast dropped the quarterbacks' ratings, when the halves correlated 0.16.)
K_STEADY = 1000


def summarize(q: pd.DataFrame, by=("qb_id",), league: float | None = None) -> pd.DataFrame:
    """Totals and rates over each group's qualifying plays (weight above zero): ``plays``, ``qbwpa`` (the sum),
    ``per_play`` (the sum over plays), both also times 100 (``qbwpa_pts``, ``per_play_pts``), and play counts by
    type. ``by`` is any columns of ``plays``' output, such as ("qb_id",), ("qb_id", "season") or ("qb_id", "event_id").

    ``per_play_steady`` (and ``_pts``) adds ``K_STEADY`` plays at the league rate before dividing. Use it to compare
    rates across different numbers of plays: a backup's 100 plays say little. ``league`` is the league rate per play;
    by default, the average over ``q``'s qualifying plays."""
    by = list(by)
    a = q[q["w"] > 0]
    pen = a["qb_type"].isin(["def_penalty", "def_penalty_other", "qb_penalty"])
    a = a.assign(_db=a["qb_type"].isin(["pass", "sack", "sack_fumble", "scramble"]),
                 _sk=a["qb_type"].isin(["sack", "sack_fumble"]), _run=a["qb_type"].isin(["run", "aborted"]), _pen=pen)
    out = a.groupby(by).agg(games=("event_id", "nunique"), plays=("qbwpa", "size"), qbwpa=("qbwpa", "sum"),
                            dropbacks=("_db", "sum"), sacks=("_sk", "sum"), runs=("_run", "sum"),
                            penalties=("_pen", "sum")).reset_index()
    if "event_id" in by:
        out = out.drop(columns="games")
    out["per_play"] = out["qbwpa"] / out["plays"]
    lg = a["qbwpa"].mean() if league is None else league
    out["per_play_steady"] = (out["qbwpa"] + K_STEADY * lg) / (out["plays"] + K_STEADY)
    out["qbwpa_pts"] = 100 * out["qbwpa"]
    out["per_play_pts"] = 100 * out["per_play"]
    out["per_play_steady_pts"] = 100 * out["per_play_steady"]
    return out


# Targets of league-average weight in a receiver's steadied rate. A receiver's WPA per target in one random half of
# his season's games correlates 0.17 with the other half, so a rate needs about 210 targets before it's half signal
# (research/player_wpa.md). A season of 100 targets is about a third signal.
K_STEADY_TGT = 200


def targets(W: pd.DataFrame, P: pd.DataFrame) -> pd.DataFrame:
    """Receiver WPA: one row per pass thrown to a player (``target_id``), from ``plays``' output ``W``, with the win
    probability change measured the way a quarterback's is (from the chance of going for it on 4th down). The passer
    has the same play in qbWPA, the way Value shares a pass. Sacks, plays a penalty wiped out, and plays cut off by
    the end of a half are left out."""
    t = W.merge(P[["event_id", "i", "kind", "target_id", "sack", "no_play"]], on=["event_id", "i"], how="left",
                validate="one_to_one")
    ok = ((t["kind"] == "pass") & t["target_id"].notna() & ~t["sack"].fillna(False).astype(bool)
          & ~t["no_play"].fillna(False).astype(bool) & ~t["after_kind"].isin(["half_end", "period_end", "gap"]))
    t = t[ok]
    base = np.where(t["wp_go"].notna(), t["wp_go"], t["wp"])
    return pd.DataFrame({"event_id": t["event_id"].to_numpy(), "i": t["i"].to_numpy(), "season": t["season"].to_numpy(),
                         "off": t["off"].astype(str).to_numpy(), "target_id": t["target_id"].astype(str).to_numpy(),
                         "wpa": (t["wp_after"] - base).to_numpy()})


def summarize_targets(t: pd.DataFrame, by=("target_id",), league: float | None = None) -> pd.DataFrame:
    """Totals and rates over each group's targets (``targets``' output): ``targets``, ``wpa`` (the sum),
    ``per_target``, and ``per_target_steady``, which adds ``K_STEADY_TGT`` targets at the league rate (``league``, by
    default the average over ``t``) before dividing."""
    out = t.groupby(list(by)).agg(targets=("wpa", "size"), wpa=("wpa", "sum")).reset_index()
    out["per_target"] = out["wpa"] / out["targets"]
    lg = t["wpa"].mean() if league is None else league
    out["per_target_steady"] = (out["wpa"] + K_STEADY_TGT * lg) / (out["targets"] + K_STEADY_TGT)
    return out
