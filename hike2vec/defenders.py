"""Defensive player values from the play-by-play.

Public play-by-play has no tracking or charting, so nobody can see who blew a coverage or who drew the double team.
It does name the defenders who make the play: NFL text lists tacklers in parentheses, sackers, interceptors, forced
fumbles and QB hits in brackets; college text, when the stats crew writes it out, does the same ("tackled by",
"sacked by", "broken up by", "QB hurry by", or "(#36 T.Durojaiye; #7 M.Bailey)").

Each credited play is worth what the defense gained on it: the league's average EPA for that kind of play (dropback
or designed run, that season) minus the play's EPA. That value is split evenly among the defenders named on it. A
tackle only counts as a play made when the play failed (it didn't reach the success threshold) or lost yards, so a
safety who drags a receiver down after 25 yards gets nothing. Sacks, interceptions, forced fumbles, pass breakups
and QB hits count whatever the result.

Value is credited EPA per game played, shrunk toward what a typical rotation player makes (PRIOR_G games of
prior weight). Impact is points per game above a replacement-level defender. Pass breakups the text doesn't name
(most of them, in the NFL) come from the box score at the league's average value of a breakup.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from .config import COLLEGE
from .epa import offense_plays
from .parse import RE_PICK_SIX, Roster, name_key, text_key

NAME = r"[A-Z][A-Za-z'\.\-]*(?:\s(?:[A-Z][A-Za-z'\.\-]*|Jr\.?|Sr\.?|II|III|IV))*"

# ------------------------------------------------------------------ NFL (gamebook style)
N_GROUP = re.compile(r"\(([^()]*)\)")
N_BRACKET = re.compile(r"\[([^\[\]]+)\]")
N_RESULT = re.compile(r"\bfor (?:-?\d+ yards?|no gain)[^()]*?(\([^()]*\))")
N_OB = re.compile(r"(?:pushed ob|ran ob)[^()]*?(\([^()]*\))")
N_SACK = re.compile(r"sacked at [^()]*?\(([^()]*)\)")
N_INT = re.compile(r"INTERCEPTED by ([A-Z][\w.'\-]*(?:\s[A-Z][\w.'\-]*)?)\s*(\(([^()]*)\))?")
N_INC = re.compile(r"pass incomplete[^.()\[]*?\(([^()]*)\)")
N_FUM = re.compile(r"FUMBLES \(([^()]*)\)")
N_SPLIT = re.compile(r"\s*[;,]\s*|\s+and\s+")


def _names(s: str | None) -> list[str]:
    if not s:
        return []
    out = []
    for x in N_SPLIT.split(s):
        x = x.strip()
        if x and re.match(r"^[A-Z][A-Za-z]{0,3}\.", x) and "-" not in x.split(".")[0]:
            out.append(x)
    return out


def nfl_credits(text: str, sack: bool, interception: bool) -> list[tuple[str, str]]:
    """[(name, role)] for one play's text. Roles: sack, int, pd, ff, hit, tkl."""
    body = text.split("REVERSED.", 1)[-1]
    body = re.split(r"\bPENALTY\b|\bPenalty on\b", body, maxsplit=1)[0]
    out: list[tuple[str, str]] = []
    if sack:
        m = N_SACK.search(body)
        out += [(n, "sack") for n in _names(m.group(1) if m else None)]
    if interception:
        m = N_INT.search(body)
        if m:
            out.append((m.group(1).strip().rstrip("."), "int"))
            out += [(n, "pd") for n in _names(m.group(3))]
            body = body[:m.start()]                  # the return's tacklers are offensive players
        elif m := RE_PICK_SIX.match(body):           # a return for a touchdown names only the interceptor, in full
            out.append((m.group(1), "int"))
    else:
        m = N_INC.search(body)
        out += [(n, "pd") for n in _names(m.group(1) if m else None)]
    for m in N_FUM.finditer(body):
        out += [(n, "ff") for n in _names(m.group(1))]
    for m in N_BRACKET.finditer(body):
        out += [(n, "hit") for n in _names(m.group(1))]
    if not sack and not interception:
        first = body.split("FUMBLES", 1)[0]
        m = N_RESULT.search(first) or N_OB.search(first)
        if m:
            out += [(n, "tkl") for n in _names(m.group(1)[1:-1])]
    return out


# ------------------------------------------------------------------ college (three styles)
C_NUM = re.compile(r"#\d+\s*")
C_TKL_PAREN = re.compile(r"\((#\d+[^()]*)\)")
C_TKL = re.compile(rf"tackled by ({NAME}(?:\s(?:and|,)\s{NAME})*)")
C_SACKBY = re.compile(rf"sacked by ((?:#\d+\s*)?{NAME}(?:\s*(?:and|;|,)\s*(?:#\d+\s*)?{NAME})*)")
C_INTBY = re.compile(rf"intercepted(?: by)?(?: for a TD)? ((?:#\d+\s*)?{NAME})")
C_BREAK = re.compile(rf"(?:[Bb]roken up|PBU|[Pp]ass defended|[Dd]eflected) by ((?:#\d+\s*)?{NAME})")
C_HURRY = re.compile(rf"(?:QB hurry|QB hit|[Hh]urried) by ((?:#\d+\s*)?{NAME}(?:\s*(?:and|;|,)\s*(?:#\d+\s*)?{NAME})*)")
C_SACK_PAREN = re.compile(r"sacked for (?:a )?loss[^()]*?\((#\d+[^()]*)\)")
C_RETURN = re.compile(r"\breturn(?:ed|s)?\b")
C_FORCED = re.compile(rf"forced by ((?:#\d+\s*)?{NAME})")
C_STOP = ("return", "returned", "Return", "kick", "KICK", "punt", "Punt")
C_SPLIT = re.compile(r"\s*(?:;|,|\band\b)\s*")


def _cnames(s: str | None) -> list[str]:
    if not s:
        return []
    out = []
    for x in C_SPLIT.split(C_NUM.sub("", s)):
        x = x.strip().rstrip(".")
        if x and x[0].isupper() and x.upper() not in ("TEAM", "TM") and not x.startswith("TEAM"):
            out.append(x)
    return out


def college_credits(text: str, sack: bool, interception: bool) -> list[tuple[str, str]]:
    body = text
    out: list[tuple[str, str]] = []
    body = re.split(r"\bPENALTY\b", body, maxsplit=1)[0]
    if sack:
        m = C_SACKBY.search(body) or C_SACK_PAREN.search(body)
        out += [(n, "sack") for n in _cnames(m.group(1) if m else None)]
    if interception:
        m = C_INTBY.search(body)
        if m:
            out.append((C_NUM.sub("", m.group(1)).strip(), "int"))
            r = C_RETURN.search(body, m.end())
            body = body[:r.start()] if r else body   # the return's tacklers are offensive players
    for rx, role in ((C_BREAK, "pd"), (C_HURRY, "hit"), (C_FORCED, "ff")):
        for m in rx.finditer(body):
            out += [(n, role) for n in _cnames(m.group(1))]
    if not sack and not interception:
        m = C_TKL.search(body) or C_TKL_PAREN.search(body)
        if m:
            out += [(n, "tkl") for n in _cnames(m.group(1))]
    return out


# ------------------------------------------------------------------ crediting
ROLE_SHARE = {"sack": 1.0, "int": 1.0, "ff": 1.0, "pd": 1.0, "hit": 0.5, "tkl": 1.0}


def rosters_for(box: pd.DataFrame, extra: pd.DataFrame | None = None) -> dict[tuple[int, str], Roster]:
    """(season, team) -> name index built from that season's box scores (and, for college, ESPN's season stat
    pages, which name defenders in the seasons whose box scores don't)."""
    R: dict[tuple[int, str], Roster] = {}
    cols = ["season", "team_id", "name", "athlete_id"]
    src = [box[cols]] + ([extra[cols]] if extra is not None and len(extra) else [])
    for s, t, n, a in pd.concat(src, ignore_index=True).drop_duplicates().itertuples(index=False):
        R.setdefault((int(s), str(t)), Roster()).add(n, str(a))
    return R


ABBR = re.compile(r"^[A-Z][A-Za-z]{0,3}\.(?![A-Z]\.)")      # "T.Watt", but not "T.J. Watt", which is a name in full


def _find(R: Roster | None, nm: str):
    """The one player on this roster the name fits, or None when none or several do (two Williamses with the
    same initial on one team is common enough that guessing would hand one brother the other's tackles)."""
    if R is None or not nm:
        return None
    if ABBR.match(nm):
        ini, last = text_key(nm)
        hit = {aid for f, aid in R.by_last.get(last, []) if f.startswith(ini)}
    else:
        f0, last = name_key(nm)
        c = R.by_last.get(last, [])
        hit = {aid for f, aid in c if f == f0} or {aid for f, aid in c if f[:1] == f0[:1]}
    return next(iter(hit)) if len(hit) == 1 else None


SHARED_MARGIN = 0.7     # the best mapping's box-score mismatch must be under this share of the next best's


def _ambiguous(R: Roster | None, nm: str) -> list[str]:
    """Every player on this roster an abbreviated name could be, when it's more than one."""
    if R is None or not ABBR.match(nm):
        return []
    ini, last = text_key(nm)
    hit = sorted({aid for f, aid in R.by_last.get(last, []) if f.startswith(ini)})
    return hit if len(hit) > 1 else []


def shared_names(parsed: list, Rg: dict, box: pd.DataFrame) -> dict[tuple, str]:
    """Teammates who share a first initial and last name ("Q.Williams" fits both Quinnen and Quincy). Each game's
    gamebook gives each a form of their own: one gets the bare initial and the other a longer one ("C.Heyward"
    and "Co.Heyward", "D.Jones" and "Dj.Jones", "Q.Williams" and "Qu.Williams"). Forms can change from game to game.

    Two steps. Within a game, a player whose longer form fits only that player ("Co" is only Connor) can't also be the
    ambiguous form, so when that leaves one player, that's the answer for that game. When forms still fit more than
    one player ("Qu" fits Quincy and Quinnen), every mapping of forms to players over the team-season is scored
    against the box score in those games (sacks, tackles, and QB hits), and the best is used only when it clearly
    beats the next one. Otherwise the name stays uncredited.

    ``parsed``: (event_id, season, defense team, [(name, role)]) per play. Returns (event_id, team, text_key) -> id
    for names settled within a game, and (season, team, text_key) -> id for names settled over the team-season."""
    from itertools import permutations

    # pass 1: in each game, players named by a longer form that fits only them while a teammate shares the initial
    own: dict[tuple, set] = {}
    for ev, season, dteam, cr in parsed:
        rg = Rg.get((str(ev), str(dteam)))
        for nm, _ in cr:
            if rg is None or not ABBR.match(nm):
                continue
            ini, last = text_key(nm)
            if len(ini) < 2 or _ambiguous(rg, nm):
                continue
            a = _find(rg, nm)
            if a is not None and _ambiguous(rg, ini[:1].upper() + "." + last):
                own.setdefault((str(ev), str(dteam), last, ini[:1]), set()).add(a)
    # pass 2: settle what a game can settle, and count the rest for the team-season comparison with the box score
    out: dict[tuple, str] = {}
    txt: dict[tuple, dict[tuple, dict[str, float]]] = {}
    cands: dict[tuple, set] = {}
    for ev, season, dteam, cr in parsed:
        rg = Rg.get((str(ev), str(dteam)))
        for nm, role in cr:
            hit = _ambiguous(rg, nm)
            if not hit:
                continue
            ini, last = text_key(nm)
            left = sorted(set(hit) - own.get((str(ev), str(dteam), last, ini[:1]), set()))
            if len(left) == 1:
                out[(str(ev), str(dteam), (ini, last))] = left[0]
                continue
            grp = (int(season), str(dteam), last, ini[:1])
            cands.setdefault(grp, set()).update(left)
            c = txt.setdefault(grp, {}).setdefault((ini, str(ev)), {"tkl": 0.0, "sack": 0.0, "hit": 0.0})
            if role in ("tkl", "sack"):
                c["tkl"] += 1
            if role in ("sack", "hit"):
                c[role] += 1
    if not txt:
        return out
    b = box.copy()
    for c in ("tackles", "sacks", "qb_hits"):
        b[c] = pd.to_numeric(b[c], errors="coerce").fillna(0.0) if c in b else 0.0
    bx = b.groupby([b["event_id"].astype(str), b["athlete_id"].astype(str)])[["tackles", "sacks", "qb_hits"]].sum()
    zero = pd.Series({"tackles": 0.0, "sacks": 0.0, "qb_hits": 0.0})
    for grp, per in txt.items():
        season, team, last, _ = grp
        abbrs = sorted({ini for ini, _ in per})
        games = sorted({ev for _, ev in per})
        players = sorted(cands[grp])
        first = {}
        for g in games:
            for f, aid in Rg[(g, team)].by_last.get(last, []):
                first[aid] = f
        scores = []
        for perm in permutations(players, len(abbrs)) if len(abbrs) <= len(players) else []:
            if any(not first.get(aid, "").startswith(a) for a, aid in zip(abbrs, perm)):
                continue
            miss = 0.0
            for a, aid in zip(abbrs, perm):
                for g in games:
                    t = per.get((a, g), {"tkl": 0.0, "sack": 0.0, "hit": 0.0})
                    bt = bx.loc[(g, aid)] if (g, aid) in bx.index else zero
                    miss += (abs(t["tkl"] - bt["tackles"]) + 2 * abs(t["sack"] - bt["sacks"])
                             + abs(t["hit"] - bt["qb_hits"]))
            scores.append((miss, perm))
        scores.sort(key=lambda x: x[0])
        if not scores or (len(scores) > 1 and scores[0][0] >= SHARED_MARGIN * scores[1][0]):
            continue
        for a, aid in zip(abbrs, scores[0][1]):
            out[(season, team, (a, last))] = aid
    return out


def credits(plays: pd.DataFrame, box: pd.DataFrame, extra: pd.DataFrame | None = None,
            offense: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per credited defender per play: event, season, team (the defense), athlete, role, share, the play's
    defensive value, whether a tackle counted as a play made, and the play's index ("i"). The value is what this
    offense usually gets on a play of this kind (the league average that season plus the offense's adjusted EPA per
    play, from `offense`: season, team, epa_o) minus what it got, so stopping a good offense is worth more than
    stopping a bad one."""
    o = offense_plays(plays)
    o = o[o["def"].notna() & o["epa"].notna()].copy()
    lg = o.groupby(["season", "kind"])["epa"].transform("mean")
    adj = 0.0
    if offense is not None and len(offense):
        r = offense.assign(team=offense["team"].astype(str)).set_index(["season", "team"])["epa_o"]
        adj = r.reindex(list(zip(o["season"], o["off"].astype(str)))).fillna(0.0).to_numpy()
    o["dval"] = lg - o["epa"] + adj
    R = rosters_for(box, extra)
    Rg: dict[tuple[str, str], Roster] = {}     # that game's box score first, like the offense parser
    for e, t, n, a in box[["event_id", "team_id", "name", "athlete_id"]].itertuples(index=False):
        Rg.setdefault((str(e), str(t)), Roster()).add(n, str(a))
    fn = college_credits if COLLEGE else nfl_credits
    cols = ["event_id", "season", "def", "text", "sack", "interception", "dval", "success", "yds", "kind", "i"]
    parsed = [(r, fn(r[3] or "", bool(r[4]), bool(r[5]))) for r in o[cols].itertuples(index=False, name=None)]
    shared = shared_names([(r[0], r[1], r[2], cr) for r, cr in parsed if cr], Rg, box)

    def find(rg, ros, ev, season, dteam, n):
        a = _find(rg, n)
        if a is None and _ambiguous(rg, n):
            k = text_key(n)
            s = shared.get((str(ev), str(dteam), k)) or shared.get((int(season), str(dteam), k))
            a = s if s in _ambiguous(rg, n) else None
        return a or _find(ros, n)

    rows = []
    for (ev, season, dteam, text, sack, intc, dval, success, yds, kind, i), cr in parsed:
        if not cr:
            continue
        ros = R.get((int(season), str(dteam)))
        rg = Rg.get((str(ev), str(dteam)))
        ids = [(find(rg, ros, ev, season, dteam, n), role) for n, role in cr]
        ids = [(a, role) for a, role in ids if a]
        if not ids:
            continue
        made = (success == 0) or (yds is not None and not pd.isna(yds) and yds <= 0)
        n_by_role: dict[str, int] = {}
        for _, role in ids:
            n_by_role[role] = n_by_role.get(role, 0) + 1
        seen = set()
        for a, role in ids:
            if (a, role) in seen:
                continue
            seen.add((a, role))
            rows.append((ev, int(season), str(dteam), a, role, 1.0 / n_by_role[role], float(dval), bool(made), kind, i))
    return pd.DataFrame(rows, columns=["event_id", "season", "team_id", "athlete_id", "role", "share", "dval", "made", "kind",
                                       "i"])


# ------------------------------------------------------------------ season values
PRIOR_G = 6.0          # games of prior weight
WEIGHT = {"sack": 1.0, "int": 1.0, "ff": 1.0, "hit": 0.5, "tkl": 1.0}
TACKLE = 0.25          # tackles keep a quarter of their share (best at predicting next season's team defense)
# seasons whose play text names tacklers: the NFL's from 2009 (2008's text has no names), college's only from 2025
# (ESPN's college text dropped tacklers from 2014 through 2024 and named them in only some games before that)
FIRST_SEASON = 2025 if COLLEGE else 2009
MIN_TACKLES = 10       # a game counts only if its text names at least this many of the defense's tacklers
GROUP = {"DE": "DL", "DT": "DL", "NT": "DL", "DL": "DL", "EDGE": "DL", "LB": "LB", "OLB": "LB", "ILB": "LB", "MLB": "LB",
         "CB": "DB", "S": "DB", "SS": "DB", "FS": "DB", "DB": "DB", "SAF": "DB", "NB": "DB"}


def play_values(C: pd.DataFrame) -> pd.DataFrame:
    """Each credited defender's points on each play. The play's defensive value (only when the defense won it) is
    split across everyone named, by role weight; tackles count only on plays made, at TACKLE of their share. Text
    pass breakups are dropped: the box score counts them (NFL text names about 3 percent)."""
    c = C[(C["role"] != "pd") & ((C["role"] != "tkl") | C["made"])].copy()
    c["w"] = c["role"].map(WEIGHT) * c["share"]
    tot = c.groupby(["event_id", "team_id", "dval", "kind"], sort=False)["w"].transform("sum")
    c["pts"] = np.clip(c["dval"], 0, None) * c["w"] / tot * np.where(c["role"] == "tkl", TACKLE, 1.0)
    return c


def pd_value(plays: pd.DataFrame) -> pd.Series:
    """season -> the average defensive value of an incomplete pass (what a box-score pass breakup is worth)."""
    o = offense_plays(plays)
    o = o[o["epa"].notna()]
    lg = o.groupby(["season", "kind"])["epa"].transform("mean")
    inc = o[(o["kind"] == "pass") & ~o["complete"].astype(bool) & ~o["sack"].astype(bool) & ~o["interception"].astype(bool)]
    return (lg[inc.index] - inc["epa"]).groupby(inc["season"]).mean()


def season_values(C: pd.DataFrame, box: pd.DataFrame, pdv: pd.Series) -> pd.DataFrame:
    """Per player, season and team: games, credited plays by role, box-score counts, and points credited (EPA).
    Only games whose text names the defense's tacklers count, for both the credits and the games played."""
    tk = C[C["role"] == "tkl"].groupby(["event_id", "team_id"]).size()
    covered = set(tk[tk >= MIN_TACKLES].index)
    C = C[[(e, t) in covered for e, t in zip(C["event_id"].astype(str), C["team_id"])]] if len(C) else C
    pv = play_values(C)
    key = ["season", "team_id", "athlete_id"]
    out = pv.groupby(key)["pts"].sum().rename("pts").to_frame()
    for role in ("sack", "int", "ff", "hit", "tkl"):
        out[f"n_{role}"] = pv[pv["role"] == role].groupby(key)["share"].sum()
    b = box[box["cats"].fillna("").str.contains("defensive|interceptions")].copy()
    b["athlete_id"] = b["athlete_id"].astype(str)
    b["team_id"] = b["team_id"].astype(str)
    b = b[[(str(e), t) in covered for e, t in zip(b["event_id"], b["team_id"])]]
    for c in ("pd", "tackles", "sacks", "tfl", "ints", "qb_hits"):
        b[c] = b[c].fillna(0.0) if c in b else 0.0
    bg = b.groupby(key).agg(g=("event_id", "nunique"), pd=("pd", "sum"), tackles=("tackles", "sum"), sacks=("sacks", "sum"),
                            tfl=("tfl", "sum"), ints=("ints", "sum"), qb_hits=("qb_hits", "sum"))
    out = bg.join(out, how="left").fillna(0.0)     # a credited player without a box line didn't play, by the box
    s = pd.Series(out.index.get_level_values("season"), index=out.index)
    out["pts_pd"] = out["pd"] * s.map(pdv).fillna(float(pdv.mean()) if len(pdv) else 0.0).to_numpy()
    out["pts"] = out["pts"] + out["pts_pd"]
    return out.reset_index()


def rate(pts, g, prior):
    """Points per game, shrunk toward the prior with PRIOR_G games of weight."""
    return (pts + PRIOR_G * prior) / (g + PRIOR_G)


def build(plays: pd.DataFrame, box: pd.DataFrame, extra: pd.DataFrame | None = None,
          offense: pd.DataFrame | None = None, post: set | None = None) -> pd.DataFrame:
    """Season table for every defender since FIRST_SEASON: games, credits, EPA credited ("def_epa"), and the shrunk
    value per game ("def_val"). The prior is what a below-average regular makes (25th percentile of regulars).
    `offense` (season, team, epa_o: the adjusted ratings' season finals) puts each play against its opponent.
    `post` (event ids) splits off the postseason: those games get their own rows, with ``post`` True, and their value
    starts from the player's regular-season one instead of the prior."""
    p = plays[plays["season"] >= FIRST_SEASON]
    b = box[box["season"] >= FIRST_SEASON].copy()
    b["athlete_id"] = b["athlete_id"].astype(str)
    b["team_id"] = b["team_id"].astype(str)
    if not len(p) or not len(b):
        return pd.DataFrame()
    C = credits(p, b, extra, offense)
    if not len(C):
        return pd.DataFrame()
    pdv = pd_value(p)
    late = lambda d: d["event_id"].astype(str).isin(post or set())  # noqa: E731
    V = season_values(C[~late(C)], b[~late(b)], pdv)
    tot = V.groupby(["season", "athlete_id"])[["pts", "g"]].transform("sum")
    reg = V[tot["g"] >= 8]
    prior = float((reg["pts"] / reg["g"]).quantile(0.25)) if len(reg) else 0.0
    V["def_val"] = rate(V["pts"], V["g"], prior)
    V["post"] = False
    if post and late(C).any():
        t = V.groupby(["season", "athlete_id"])[["pts", "g"]].sum()
        P = season_values(C[late(C)], b[late(b)], pdv)
        start = rate(t["pts"], t["g"], prior).reindex(pd.MultiIndex.from_frame(P[["season", "athlete_id"]])).fillna(prior)
        V = pd.concat([V, P.assign(def_val=rate(P["pts"], P["g"], start.to_numpy()), post=True)], ignore_index=True)
    V["def_epa"] = V["pts"]
    V.attrs["prior"] = prior
    return V


def replacement(val: pd.Series, pos: pd.Series, g: pd.Series) -> dict:
    """A replacement-level defender's value by position group: the 25th percentile of the group's regulars, and of
    all regulars (under None) for everyone else."""
    grp = pos.map(GROUP)
    reg = g >= 6
    return {None: float(val[reg].quantile(0.25)) if reg.any() else 0.0,
            **{k: float(val[reg & (grp == k)].quantile(0.25)) for k in ("DL", "LB", "DB") if (reg & (grp == k)).sum() >= 20}}


def impact(val: pd.Series, pos: pd.Series, g: pd.Series, repl: dict | None = None) -> pd.Series:
    """Points per game above a replacement-level defender at the same position group (``replacement``; these players'
    own unless given)."""
    repl = repl or replacement(val, pos, g)
    return val - pos.map(GROUP).map(repl).fillna(repl[None])
