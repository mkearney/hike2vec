"""Compact ESPN summaries -> per-season tables (data/<league>/processed/):

* ``games_<S>.parquet``: one row per game (teams, score, venue, week, round, closing line).
* ``plays_<S>.parquet``: one row per play with down, distance, field position, clock, wall-clock time, score, play
  kind (pass / rush / special / penalty / other), the passer, rusher and target parsed from ESPN's play text,
  descriptive tags (shotgun, no huddle, deep or short, run direction), and from playtext.py the play's penalty, air
  yards and yards after catch.
* ``players_<S>.parquet``: one row per player per game from ESPN's box score.

Completed seasons are parsed once and reused; the current season is re-parsed each run (a few seconds). Raising
PARSE_VERSION re-parses every season once, for a fix that changes already-parsed tables.
"""
from __future__ import annotations

import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

from .config import COLLEGE, PROC, RAW, current_season
from .espn import round_of
from .http import read_gz
from .playtext import add_details

# Raise when a parsing fix changes tables already on disk. 2: home-team punt spots (fix_punt_spots). 3: wall-clock
# time, penalties, air yards and yards after catch. 4: NFL names on scoring plays, direct snaps, reversed calls,
# interceptions (the receiver), and games that spell every name out, plus fix_pick_sixes and fix_nicknames. 5: field
# position from the yard line (spot), goal-to-go distances listed as 0, no down on a kickoff, and college names the text
# and the box score write differently.
PARSE_VERSION = 5

PASS_T = {"24", "3", "67", "7", "26", "36", "80", "51"}
RUSH_T = {"5", "68"}
FUMBLE_T = {"9", "29", "39"}
SPECIAL_T = {"52", "53", "12", "32", "34", "59", "60", "17", "18", "37", "38", "30", "57", "61", "62", "40"}
NONPLAY_T = {"2", "21", "65", "66", "74", "75", "70", "79", "0", "41", "43"}

# plays that leave the ball where it was, or kick it away (spot)
STILL_T = {"3", "52", "17", "37", "59", "60", "18", "38", "40"}
RE_STILL = re.compile(r"pass incomplete|punts |punt is blocked|blocked punt|field goal(?! formation)")
# A distance of 0 means goal to go from here in. 96 percent of the next plays list 0 too, and penalties can push goal to
# go back past the 10. From farther out it's an empty row.
GOAL_TO_GO = 30
KICKOFF_T = {"53", "12", "32"}
RE_KICKOFF = re.compile(r"^(?:#\d+ )?[A-Z][\w'., \-]{1,40}? kick-?off\b")   # one listed as a penalty: "Burkhardt,Reese kickoff 34 yards"

NAME = r"[A-Z][A-Za-z]{0,3}\.\s?[A-Z][A-Za-z'\-]+(?:\.?\s?(?:[A-Z][A-Za-z'\-]+|II|III|IV))*"
LEAD = re.compile(r"^(?:\s*\([^)]*\)\s*)+")
RE_ACTOR = re.compile(rf"^({NAME})\.?\s+(pass|sacked|scrambles|up the middle|left|right|rush|for|to|kneels|spiked|"
                      rf"FUMBLES|Aborted|steps|ran|runs|middle|end)")
RE_ACTOR_LATE = re.compile(rf"(?:^|[\s)}}\]])({NAME})\.?\s+"
                           r"(pass|sacked|scrambles|up the middle|(?:left|right) (?:end|tackle|guard)|kneels|spiked)\b")
# a first name spelled out, or left off, in gamebook text: "Alex Smith pass incomplete short right" (Aldon Smith was a
# teammate), "Ryan sacked at ATL 25"
RE_ACTOR_WORDS = re.compile(r"^([A-Z][A-Za-z'\-]+(?: [A-Z][A-Za-z'.\-]+){0,2})\s+(pass(?= (?:incomplete )?(?:short|deep)\b)|"
                            r"sacked(?= at)|scrambles|up the middle|(?:left|right) (?:end|tackle|guard)|kneels|spiked)\b")
RE_TRY = re.compile(r"\s*(?:\([^)]*\)\s*)*TWO-POINT")
RE_TARGET = re.compile(rf"pass (?:incomplete )?(?:(?:short|deep) )?(?:(?:left|middle|right) )?(?:intended for |to )({NAME})")
RE_DEPTH = re.compile(r"pass (?:incomplete |complete )?(short|deep)")
RE_DIR = re.compile(r"(left end|left tackle|left guard|up the middle|right guard|right tackle|right end)")
RE_SHORT = re.compile(rf"(?:^|[\s)]){NAME}\s+(?:pass|sacked|scrambles|up the middle|left|right|kneels|punts|kicks)\b")
# Scoring plays spell names out, in a few forms that changed over the years: "Jared Cook Pass From Aaron Rodgers for 1
# Yd", "Travis Kelce 19 Yd pass from Patrick Mahomes (Harrison Butker Kick)", "Todd Gurley II 7 Yard Rush G.Zuerlein
# extra point is GOOD", "Josh Norman 46 Yrd Interception Return G.Gano extra point is GOOD"
YDS = r"(?:Yds?|Yards?|Yrds?)"
RE_TD_PASS = re.compile(rf"^([A-Z][\w'.\- ]+?)(?: \d+ {YDS})? [Pp]ass [Ff]rom ([A-Z][\w'.\- ]+?)(?= for |\s*\(|\s*$)")
RE_TD_RUSH = re.compile(rf"^([A-Z][\w'.\- ]+?) \d+ {YDS} (?:Rush|Run)\b")
RE_PICK_SIX = re.compile(rf"^([A-Z][\w'.\- ]+?) \d+ {YDS} Interception Return\b")
NOISE = re.compile(rf"(?:[A-Z][\w.'\- ]+? reported in as eligible[^.]*\.|[Dd]irect [Ss]nap(?: to (?:{NAME}|[^.]+))?\.|"
                   r"[A-Z][\w.'\- ]+? (?:in|at) (?:at )?(?:QB|quarterback)\.)\s*")
SUFFIX = re.compile(r"\b(jr|sr|ii|iii|iv|v)\b\.?", re.I)
# college play text names players in full ("Rocco Becht pass complete to Dominic Overby for 6 yds"), with initials on
# some scoring plays ("R. Becht pass to D. Overby for 23 yds for a TD") and "Last, First" on some penalty plays
C_PASS = re.compile(r"^(.+?) pass(?:es)?\b")
C_SACK = re.compile(r"^(.+?) sacked\b")
C_RUSH = re.compile(r"^(.+?) (?:run|rush|rushed|runs|scrambles?)\b")
C_TARGET = re.compile(r"\bpass(?: complete| incomplete)?(?: short| deep)?(?: left| middle| right)? (?:to|intended for) (.+?)"
                      r"(?= for |,| \(|\.\s*$|\s*$| caught| dropped| thrown)")
# a third style from NCAA stats crews: "Shotgun #4 Z.Eckhaus pass complete short left to #18 J.Meredith caught at ..."
C_FORMATION = re.compile(r"^(?:No Huddle-Shotgun|No Huddle|Shotgun|Pistol)\s+", re.I)
C_JERSEY = re.compile(r"#\d+\s*")
C_TD_PASS = re.compile(r"^(.+?) \d+ (?:Yd|Yard|Yds) [Pp]ass [Ff]rom (.+?)(?= \(|,|\.?\s*$)")
C_TD_RUSH = re.compile(r"^(.+?) \d+ (?:Yd|Yard|Yds) (?:Run|Rush)\b")
# a short name is one initial and a last name ("R. Becht", "T.von Grote"). Two initials are a first name ("C.J. Stroud").
C_INITIAL = re.compile(r"^[A-Z][A-Za-z]?\.\s?(?![A-Z]\.)[A-Za-z]")
C_INITIALS = re.compile(r"^((?:[A-Z]\.){2,})(?=[A-Z][a-z'])")      # "C.J.Stroud", with no space before the last name
C_SUFFIX_FIRST = re.compile(r"^(Jr|Sr|II|III|IV)\b\.?\s*(\S.*)$")      # "Jr. Bert Emanuel"
RE_NAME = re.compile(r"[A-Z][A-Za-z]{0,3}\.\s?[A-Z][A-Za-z'\-]+")      # a short name, up to the first word of the last name
NAME_INITIAL = re.compile(r"^[A-Z][A-Za-z]{0,3}\.\s?[A-Z]")    # "A.St. Brown", "Aa.Rodgers": a box-score short name
C_LASTFIRST = re.compile(r"^([A-Z][\w'\-]+(?: (?:Jr\.|Sr\.|II|III|IV|[A-Z][\w'\-]+))*), ?([A-Z][\w'.\-]+(?: [A-Z][\w'.\-]+)*)$")
SMALL_WORDS = {"van", "von", "der", "den", "del", "dos", "las", "los"}      # too common in last names to match on


def _clock(s) -> float:
    try:
        m, sec = str(s).split(":")
        return int(m) * 60 + float(sec)
    except Exception:
        return np.nan


def _num(x):
    try:
        return float(str(x).replace(",", ""))
    except (TypeError, ValueError):
        return np.nan


def _plain(s: str) -> str:
    """Lowercase, without accents or a suffix: "Colón Jr." -> "colon "."""
    return SUFFIX.sub("", unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower())


def _key_last(s: str) -> str:
    return re.sub(r"[^a-z]", "", _plain(s))


def _words(last: str) -> set[str]:
    """The words of a last name: "Alan Richter" -> alan and richter, "Moreno-Cropper" -> moreno and cropper."""
    w = {re.sub(r"[^a-z]", "", x) for x in re.split(r"[\s\-]+", _plain(last))}
    return {x for x in w if len(x) > 2 and x not in SMALL_WORDS}


def name_key(display: str) -> tuple[str, str]:
    """'Amon-Ra St. Brown' -> ('amonra', 'stbrown'): first name and everything after it, letters only."""
    parts = str(display).split(" ", 1)
    first = re.sub(r"[^a-z]", "", parts[0].lower())
    return first, _key_last(parts[1] if len(parts) > 1 else parts[0])


def text_key(abbr: str) -> tuple[str, str]:
    """'A.St. Brown' -> ('a', 'stbrown')."""
    ini, _, last = abbr.partition(".")
    return re.sub(r"[^a-z]", "", ini.lower()), _key_last(last)


def _cname(x: str | None) -> str | None:
    """Tidy a college name from play text: "Becht, Rocco" -> "Rocco Becht"; drop trailing punctuation, and the kind of pass
    ("T.J. Yates middle", in 2009 to 2013)."""
    if not x or x.strip() == "N/A":
        return None
    x = x.strip().rstrip(".,")
    if COLLEGE:
        x = re.sub(r"(?: [a-z]+)+$", "", x)
    m = C_LASTFIRST.match(x)
    if m:
        x = f"{m.group(2)} {m.group(1)}"
    x = C_INITIALS.sub(r"\1 ", C_SUFFIX_FIRST.sub(r"\2 \1", x))
    if not x or not x[0].isupper() or len(x) > 40 or x.lower().startswith(("team", "penalty")):
        return None
    return x


def nfl_actor(body: str) -> re.Match | None:
    """The passer or runner in gamebook text and what he did (groups 1 and 2). Usually that's how the text starts:
    "J.Allen pass short left to K.Shakir". Some plays put a note first: "#7 T.Hill at quarterback. T.Hill right end"."""
    head = body.split("TWO-POINT", 1)[0]
    return RE_ACTOR.match(head) or RE_ACTOR_LATE.search(head) or RE_ACTOR_WORDS.match(head)


def college_actors(body: str, kind: str) -> tuple[str | None, str | None, str | None]:
    """(passer, rusher, target) from a college play's text."""
    body = C_FORMATION.sub("", C_JERSEY.sub("", body)).strip()
    passer = rusher = tgt = None
    m = C_TD_PASS.match(body)
    if m:
        return _cname(m.group(2)), None, _cname(m.group(1))
    m = C_TD_RUSH.match(body)
    if m:
        return None, _cname(m.group(1)), None
    if kind == "pass":
        m = C_SACK.match(body) or C_PASS.match(body)
        passer = _cname(m.group(1)) if m else None
        if not passer:
            m = C_RUSH.match(body)                       # scramble filed as a pass play
            passer = _cname(m.group(1)) if m else None
        t = C_TARGET.search(body)
        tgt = _cname(t.group(1)) if t else None
    elif kind == "rush":
        m = C_RUSH.match(body)
        rusher = _cname(m.group(1)) if m else None
    return passer, rusher, tgt


def spot(s: list, home_id: str, still: bool) -> float | None:
    """Yards to the end zone, from one end of a compact play: [down, distance, yards to the end zone, team, yard line].

    ESPN gives field position twice: the distance to the end zone, and a yard line counted from the home team's goal
    line. In the NFL the distance is wrong on many plays where the ball doesn't move or gets kicked away: 7 to 8 of
    every 10 incompletions from 2021 to 2023, field goals before 2014, and many punts. The yard line is right on those
    (`still`). On other plays the yard line is sometimes where the play ended, so the distance is used. Checked against
    nflverse on 325,000 plays in eight seasons, the distance alone is wrong on 7.6 percent of plays, and this on 0.04.
    College has the opposite problem: its yard line is often 0, so it only fills in for a blank distance.
    """
    dist = s[2]
    line = s[4] if len(s) > 4 else None      # summaries saved before format 3 have none
    if line is None or s[3] in (None, "None"):
        return dist
    line = 100 - line if str(s[3]) == home_id else line
    blank = dist is None or not 1 <= dist <= 99
    return line if 1 <= line <= 99 and (blank or (still and not COLLEGE)) else dist


def situation(s: list, yl: float | None, kickoff: bool) -> tuple[float | None, float | None]:
    """The down and distance a play starts with.

    A kickoff has neither. College lists its kickoffs as first and ten, which taught expected points that a first down
    at your own 35 is worth a point less than it is, and told the win probability model the wrong team had the ball.
    College also lists goal to go as "and 0" on most plays before 2022, so the distance becomes the yards to the goal.
    """
    down, togo = s[0], s[1]
    if kickoff:
        return None, None
    if togo is not None and togo <= 0 and yl is not None and 1 <= yl <= GOAL_TO_GO:
        togo = yl
    return down, togo


class Roster:
    """Name -> ESPN athlete id for one team, built from box scores (game first, then the whole season)."""

    def __init__(self):
        self.by_last: dict[str, list[tuple[str, str]]] = {}
        self.by_word: dict[str, list[tuple[str, str, str]]] = {}

    def add(self, display: str, aid: str):
        f, last = name_key(display)
        lst = self.by_last.setdefault(last, [])
        if (f, aid) not in lst:
            lst.append((f, aid))
            for w in _words(str(display).partition(" ")[2]):
                self.by_word.setdefault(w, []).append((f, last, aid))

    def _shared(self, first: str, last: str) -> list[str]:
        """The one college player whose last name shares a word with this one and whose first name starts the same. Box
        scores have John Alan Richter, Jalen Moreno-Cropper, and Matt Quinn Johnson where the text has J.Richter, Jalen
        Cropper, and Matt Johnson."""
        c = [x for w in _words(last) for x in self.by_word.get(w, []) if first and x[0].startswith(first)] if COLLEGE else []
        return [c[0][2]] if len({x[:2] for x in c}) == 1 else []

    def find_full(self, display: str | None):
        if not display:
            return None
        f, last = name_key(display)
        c = self.by_last.get(last, [])
        if " " not in display.strip():                  # a last name alone: only if one teammate has it
            return c[0][1] if len({aid for _, aid in c}) == 1 else None
        rest = display.strip().partition(" ")[2]
        hit = ([aid for ff, aid in c if ff == f] or self._shared(f, rest) or [aid for ff, aid in c if ff[:1] == f[:1]]
               or self._shared(f[:1], rest))
        return hit[0] if hit else None

    def find(self, abbr: str | None):
        """The player a short name fits. The pattern can't always tell where a name ends ("T.Gerhart INTERCEPTED by",
        "A.Brown. Coverage by"), so words come off the end until the rest is a name on the roster."""
        first, _, rest = (abbr or "").partition(".")
        while abbr and "." in abbr:
            ini, last = text_key(abbr)
            hit = [aid for f, aid in self.by_last.get(last, []) if f.startswith(ini)]
            if hit:
                return hit[0]
            abbr = re.sub(r"[.\s]+[^.\s]*[.\s]*$", "", abbr)
        hit = self._shared(first.lower(), rest)
        return hit[0] if hit else None


def _box_players(js: dict) -> pd.DataFrame:
    COLS = {"passing": {"completions/passingAttempts": ("pass_cmp", "pass_att"), "passingYards": "pass_yds",
                        "passingTouchdowns": "pass_td", "interceptions": "pass_int", "sacks-sackYardsLost": ("sacked", "sack_yds"),
                        "adjQBR": "qbr"},
            "rushing": {"rushingAttempts": "rush_att", "rushingYards": "rush_yds", "rushingTouchdowns": "rush_td"},
            "receiving": {"receptions": "rec", "receivingYards": "rec_yds", "receivingTouchdowns": "rec_td", "receivingTargets": "targets"},
            "fumbles": {"fumbles": "fum", "fumblesLost": "fum_lost"},
            "defensive": {"totalTackles": "tackles", "soloTackles": "solo", "sacks": "sacks", "tacklesForLoss": "tfl",
                          "passesDefended": "pd", "QBHits": "qb_hits", "defensiveTouchdowns": "def_td"},
            "interceptions": {"interceptions": "ints", "interceptionYards": "int_yds", "interceptionTouchdowns": "int_td"},
            "kickReturns": {"kickReturns": "kr", "kickReturnYards": "kr_yds", "kickReturnTouchdowns": "kr_td"},
            "puntReturns": {"puntReturns": "pr", "puntReturnYards": "pr_yds", "puntReturnTouchdowns": "pr_td"},
            "kicking": {"fieldGoalsMade/fieldGoalAttempts": ("fgm", "fga"), "extraPointsMade/extraPointAttempts": ("xpm", "xpa"),
                        "longFieldGoalMade": "fg_long", "totalKickingPoints": "kick_pts"},
            "punting": {"punts": "punts", "puntYards": "punt_yds", "puntsInside20": "punt_in20"}}
    rows: dict[tuple[str, str], dict] = {}
    for blk in js.get("box_players", []):
        m = COLS.get(blk["cat"])
        if not m:
            continue
        keys = blk.get("keys") or []
        for a in blk["athletes"]:
            r = rows.setdefault((blk["team"], a["id"]), {"team_id": blk["team"], "athlete_id": a["id"], "name": a["name"],
                                                         "jersey": a.get("jersey")})
            r.setdefault("cats", set()).add(blk["cat"])
            for k, v in zip(keys, a.get("stats") or []):
                col = m.get(k)
                if col is None:
                    continue
                if isinstance(col, tuple):
                    p = re.split(r"[/-]", str(v))
                    for c, x in zip(col, p):
                        r[c] = _num(x)
                else:
                    r[col] = _num(v)
    out = pd.DataFrame(list(rows.values()))
    if len(out):
        out["cats"] = out["cats"].map(lambda s: ",".join(sorted(s)))
    return out


def parse_game(js: dict, rosters: dict[str, Roster]) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    teams = {t["homeAway"]: t for t in js["teams"]}
    h, a = teams["home"], teams["away"]
    gid = js["id"]
    ln = js.get("line") or {}
    # ESPN pickcenter "spread" is from the home team's view (negative = home favored) in recent seasons; "details"
    # ("NE -11") names the favorite, which settles the sign whenever it is present
    spread = ln.get("spread")
    if COLLEGE and int(js.get("season") or 0) < 2013:
        spread = None     # ESPN's 2012 college lines name the underdog as the favorite; earlier seasons have none
    if spread is not None and ln.get("details"):
        det = str(ln["details"]).split()
        try:
            fav, pts = det[0], abs(float(det[-1]))
            spread = -pts if fav == h["abbr"] else (pts if fav == a["abbr"] else spread)
        except (ValueError, IndexError):
            pass
    game = {"event_id": gid, "date": js.get("date"), "neutral": bool(js.get("neutral")),
            "home_id": h["id"], "away_id": a["id"], "home_abbr": h["abbr"], "away_abbr": a["abbr"],
            "home_pts": _num(h.get("score")), "away_pts": _num(a.get("score")),
            "ot": len(h.get("linescores") or []) > 4, "home_line": spread, "total_line": ln.get("total"),
            "line_provider": ln.get("provider"), "venue": (js.get("venue") or {}).get("name"),
            "city": (js.get("venue") or {}).get("city"), "state": (js.get("venue") or {}).get("state"),
            "grass": (js.get("venue") or {}).get("grass")}
    box = _box_players(js)
    for t in (h["id"], a["id"]):
        rosters.setdefault(t, Roster())
    if len(box):
        for r in box.itertuples():
            rosters[r.team_id].add(r.name, r.athlete_id)
    rows = []
    prev_h = prev_a = 0
    # A dozen NFL games (2011 to 2013) read like college text: "Peyton Manning pass complete to Demaryius Thomas". Four
    # others tell every play both ways, and those keep the names from the short version so no play counts twice.
    spelled_out = not COLLEGE and not any(RE_SHORT.search(p.get("text") or "") for p in js.get("plays", []))
    for i, p in enumerate(fix_order(js.get("plays", []))):
        typ = str(p.get("type"))
        s, e = p.get("s") or [None] * 4, p.get("e") or [None] * 4
        hs, as_ = p.get("hs"), p.get("as")
        hs = prev_h if hs is None else hs
        as_ = prev_a if as_ is None else as_
        dh, da = hs - prev_h, as_ - prev_a
        prev_h, prev_a = hs, as_
        text = p.get("text") or ""
        ruled = text.split("REVERSED.", 1)[-1]
        body = text if not ruled.strip() or RE_TRY.match(ruled) else ruled      # a review of the try leaves the touchdown
        body = LEAD.sub("", NOISE.sub("", LEAD.sub("", body)))
        low = text.lower()
        if typ in NONPLAY_T:
            kind = "other"
        elif typ in PASS_T:
            kind = "pass"
        elif typ in RUSH_T:
            kind = "pass" if "scrambles" in low else "rush"
        elif typ in FUMBLE_T:
            kind = ("special" if any(w in low for w in ("punts", "kicks", "field goal", "punt return")) else
                    "pass" if any(w in low for w in (" pass ", "sacked", "scrambles")) else "rush")
        elif typ in SPECIAL_T:
            kind = "special"
        elif typ == "8":
            kind = "penalty"
        else:
            kind = "pass" if (" pass " in low or "sacked" in low) else "other"
        yl = spot(s, h["id"], typ in STILL_T or bool(RE_STILL.search(low)))
        down, togo = situation(s, yl, typ in KICKOFF_T or (kind not in ("pass", "rush") and bool(RE_KICKOFF.search(text))))
        off = str(s[3]) if s[3] not in (None, "None") else (p.get("dt") or None)
        off = off if off in (h["id"], a["id"]) else None
        de = (a["id"] if off == h["id"] else h["id"]) if off else None
        R = rosters.get(off) if off else None
        if COLLEGE:
            passer, rusher, tgt = college_actors(body, kind)
            look = lambda nm: (R.find if C_INITIAL.match(nm) else R.find_full)(nm) if R and nm else None  # noqa: E731
        else:
            body = body.strip()
            actor = nfl_actor(body)
            actor = actor.group(1) if actor else None
            tgt = RE_TARGET.search(body)
            tgt = tgt.group(1) if tgt else None
            passer = rusher = None
            if kind == "pass" and actor:
                passer = actor
            elif kind == "rush" and actor:
                rusher = actor
            full = {}
            m = RE_TD_PASS.match(body)
            if m:
                kind = "pass" if kind in ("other", "rush") else kind
                full = {"target": m.group(1), "passer": m.group(2)}
            else:
                m = RE_TD_RUSH.match(body)
                if m:
                    full = {"rusher": m.group(1)}
                elif spelled_out or " for a td" in low:
                    full = dict(zip(("passer", "rusher", "target"), college_actors(body, kind)))
            if full:
                passer, rusher, tgt = full.get("passer"), full.get("rusher"), full.get("target")
            look = lambda nm: (R.find_full if full or "." not in nm else R.find)(nm) if R and nm else None  # noqa: E731
        dep = RE_DEPTH.search(body)
        dirm = RE_DIR.search(body) if kind == "rush" else None
        rows.append({
            "event_id": gid, "i": i, "drive": p.get("d"), "type": typ, "kind": kind, "q": p.get("q"),
            "clock": _clock(p.get("clk")), "off": off, "def": de,
            "down": down, "togo": togo, "yl100": yl, "e_down": e[0], "e_togo": e[1], "e_yl100": spot(e, h["id"], True),
            "e_team": str(e[3]) if e[3] not in (None, "None") else None,
            "yds": p.get("yds"), "hs": hs, "as": as_, "dh": dh, "da": da, "scoring": bool(p.get("score")),
            "turnover": bool(p.get("to")), "penalty": bool(p.get("pen")) or "penalty" in low,
            "no_play": "no play" in low, "sack": typ in ("7", "80") or "sacked" in low,
            "scramble": "scrambles" in low, "interception": "intercepted" in low or "interception return" in low,
            "fumble_lost": typ in ("29", "39", "80") or ("fumbles" in low and "recovered by" in low and typ not in ("9",)),
            "td": "touchdown" in low or " for a td" in low, "kneel": "kneels" in low or "takes a knee" in low or "kneel down" in low, "spike": "spiked" in low,
            "shotgun": "shotgun" in low, "no_huddle": "no huddle" in low,
            "deep": (dep.group(1) == "deep") if dep else None, "run_dir": dirm.group(1) if dirm else None,
            "complete": typ in ("24", "67") or (kind == "pass" and " pass " in low and "incomplete" not in low
                                               and "intercepted" not in low and not ("sacked" in low)),
            "passer": passer, "rusher": rusher, "target": tgt,
            "passer_id": look(passer), "rusher_id": look(rusher), "target_id": look(tgt),
            "text": text, "wallclock": p.get("wc"), "yac": p.get("yac"), "_pd": p.get("pd"),
        })
    plays = pd.DataFrame(rows)
    if len(plays):
        plays = fix_nicknames(fix_pick_sixes(fix_punt_spots(plays, h["id"])), box)
        plays["wallclock"] = pd.to_datetime(plays["wallclock"], utc=True, errors="coerce")

        def find(team: str | None, name: str | None) -> str | None:
            R = rosters.get(team) if team else None
            nm = (_cname(name) or name) if name else None
            if not R or not nm:
                return None
            return (R.find if re.match(C_INITIAL if COLLEGE else NAME_INITIAL, nm) else R.find_full)(nm)
        plays = add_details(plays, {h["id"]: h, a["id"]: a}, find)
    return game, plays, box


def fix_order(plays: list[dict]) -> list[dict]:
    """Put a score that's listed too early back in place.

    ESPN splits a few drives a season in two and lists the touchdown or field goal ahead of the second half. The score
    jumps on that row, falls back for the plays that led to it (most have more time on the clock), and jumps again at the
    kickoff. The row moves to just before the score comes back.
    """
    plays = list(plays)
    for i in range(len(plays) - 3, -1, -1):
        p = plays[i]
        if not p.get("score") or p.get("hs") is None or p.get("as") is None:
            continue
        back = next((j for j in range(i + 1, min(i + 40, len(plays)))
                     if (plays[j].get("hs") or 0) >= p["hs"] and (plays[j].get("as") or 0) >= p["as"]), i)
        early = [x.get("q") == p.get("q") and _clock(x.get("clk")) > _clock(p.get("clk")) for x in plays[i + 1:back]]
        if 2 * sum(early) > len(early):
            plays.insert(back - 1, plays.pop(i))
    return plays


def fix_punt_spots(plays: pd.DataFrame, home_id: str) -> pd.DataFrame:
    """Put the home team's punts back where they started.

    Since late in the 2024 NFL season, ESPN measures the start of the home team's punts from the wrong end of the
    field: a punt from the punter's own 37 is listed as starting at the opponent's 37. That made a failed third down
    before a punt look nearly free. Each home punt is checked against where the play before it ended (same offense,
    yard line minus yards gained). When most of a game's home punts sit at the mirror image of that spot, all of
    them are flipped. Games without the problem are left alone.
    """
    low = plays["text"].fillna("").str.lower()
    down = pd.to_numeric(plays["down"], errors="coerce")
    yl = pd.to_numeric(plays["yl100"], errors="coerce")
    has = down.between(1, 4) & yl.notna() & plays["off"].notna()
    punt = has & (plays["off"] == home_id) & low.str.contains(r" punts |punt is blocked|blocked punt", regex=True)
    if not punt.any():
        return plays
    s = plays[has]
    exp = (yl[has] - pd.to_numeric(s["yds"], errors="coerce")).shift().reindex(plays.index)
    same = (s["off"] == s["off"].shift()).reindex(plays.index, fill_value=False)
    vote = punt & same & exp.notna() & ((exp - 50).abs() > 2)
    mirrored = vote & ((yl - (100 - exp)).abs() <= 1)
    straight = vote & ((yl - exp).abs() <= 1)
    if mirrored.sum() > straight.sum():
        plays = plays.copy()
        plays.loc[punt, "yl100"] = 100 - yl[punt]
    return plays


def fix_pick_sixes(plays: pd.DataFrame) -> pd.DataFrame:
    """Name the passer on an interception returned for a touchdown.

    Since 2014 these plays carry the scoring summary's text ("Josh Norman 46 Yrd Interception Return"), which names only
    the defender. The passer is whoever dropped back for that offense most recently, or next when it was the team's
    first dropback of the game.
    """
    six = plays["text"].fillna("").str.match(RE_PICK_SIX) & plays["passer_id"].isna() & (plays["kind"] == "pass")
    if not six.any():
        return plays
    plays = plays.copy()
    drop = (plays["kind"] == "pass") & plays["passer_id"].notna() & ~plays["no_play"]
    for c in ("passer", "passer_id"):
        by = plays[c].astype(object).where(drop).groupby(plays["off"])
        plays.loc[six, c] = by.ffill().fillna(by.bfill())[six]
    return plays


def fix_nicknames(plays: pd.DataFrame, box: pd.DataFrame) -> pd.DataFrame:
    """Name the players the play text and the box score call by different names.

    The box score has Hollywood Brown and Robbie Chosen, and the text has M.Brown and R.Anderson. A name that fits nobody
    goes to the one teammate with that last name who has more runs or targets in the box score than in the plays. Without
    one, it goes to the only teammate with that first initial who has none in the plays, if the counts agree. College adds
    passers, counts catches (its box scores have no targets), and with five or more plays takes any first initial, since
    some of its text has names backwards ("Sneed Dalton").
    """
    if not len(box):
        return plays
    use = plays["kind"].isin(["pass", "rush"]) & ~plays["no_play"]
    roles = [("rusher", "rush_att", use), ("target", "targets", use)]
    if COLLEGE:
        roles = [("passer", "pass_att", use & ~plays["sack"]), ("rusher", "rush_att", use), ("target", "rec", use & plays["complete"])]
        box = box[box["name"].str.strip() != "Team"]
    for role, count, counted in roles:
        lost = plays[use & plays[role].notna() & plays[f"{role}_id"].isna()]
        if count not in box or not len(lost):
            continue
        b = box.assign(n=pd.to_numeric(box[count], errors="coerce"), first=box["name"].map(lambda x: name_key(x)[0]),
                       last=box["name"].map(lambda x: name_key(x)[1]),
                       named=box["athlete_id"].map(plays.loc[counted, f"{role}_id"].value_counts()).fillna(0))
        b = b[b["n"] > b["named"]]
        key = lost[role].map(lambda x: text_key(m.group()) if (m := RE_NAME.match(x)) else name_key(x))
        for (off, ini, last), idx in lost.groupby(["off", key.str[0].str[:1], key.str[1]]).groups.items():
            n, mine = int(counted[idx].sum()), b[b["team_id"] == off]
            hit = mine[mine["last"] == last]
            if len(hit) != 1 and n:
                fits = mine[(mine["named"] == 0) & ((mine["n"] - n).abs() <= 1)]
                hit = fits[fits["first"].str[:1] == ini]
                if COLLEGE and n >= 5 and not len(hit):
                    hit = fits.drop_duplicates("name")
            if len(hit) == 1:
                plays.loc[idx, f"{role}_id"] = hit["athlete_id"].iloc[0]
    return plays


def settle_names(plays: pd.DataFrame) -> pd.DataFrame:
    """A name that fits one player in some of a college team's games is his in the rest, too. A few box scores leave out the
    quarterback, and a receiver without a catch isn't in one."""
    roles = ("passer", "rusher", "target")
    x = pd.concat([plays[["off", r, f"{r}_id"]].set_axis(["off", "name", "id"], axis=1) for r in roles]).dropna()
    who = x.groupby(["off", "name"])["id"].agg(["nunique", "first"])
    who = who.loc[who["nunique"] == 1, "first"]
    for r in roles:
        lost = plays[r].notna() & plays[f"{r}_id"].isna() & plays["off"].notna()
        plays.loc[lost, f"{r}_id"] = who.reindex(pd.MultiIndex.from_frame(plays.loc[lost, ["off", r]])).to_numpy()
    return plays


def up_to_date(season: int) -> bool:
    """True when the season's tables were parsed by the current parser."""
    stamp = PROC / f"plays_{season}.version"
    return stamp.exists() and stamp.read_text().strip() == str(PARSE_VERSION)


def parse_season(season: int, events: list[dict] | None = None, force: bool = False) -> bool:
    """Parse every summary of a season. Completed seasons are skipped when already parsed."""
    out = PROC / f"plays_{season}.parquet"
    sdir = RAW / "summaries" / str(season)
    files = sorted(sdir.glob("*.json.gz"))
    if not files:
        return False
    stamp = PROC / f"plays_{season}.version"
    if out.exists() and up_to_date(season) and not force and season < current_season():
        newest = max(f.stat().st_mtime for f in files)
        if out.stat().st_mtime > newest:
            return False
    ev = {e["event_id"]: e for e in (events or [])}
    rosters: dict[str, Roster] = {}
    loaded = [read_gz(f) for f in files]
    # pass 1: every box-score name of the season, so a target with no catch that day still resolves
    for js in loaded:
        for blk in js.get("box_players", []):
            R = rosters.setdefault(blk["team"], Roster())
            for a in blk["athletes"]:
                R.add(a["name"], a["id"])
    G, P, B = [], [], []
    for js in loaded:
        try:
            g, p, b = parse_game(js, rosters)
        except Exception as ex:  # a malformed summary should not stop the season
            print(f"  parse {js.get('id')}: {ex}")
            continue
        e = ev.get(g["event_id"], {})
        stype = e.get("stype", js.get("stype"))
        week = e.get("week", js.get("week"))
        note = e.get("note")
        g.update({"season": season, "stype": stype, "week": week, "note": note, "round": round_of(stype, week, note)})
        G.append(g)
        if len(p):
            p["season"] = season
            P.append(p)
        if len(b):
            b["event_id"] = g["event_id"]
            b["season"] = season
            b["week"] = week
            b["stype"] = stype
            B.append(b)
    games = pd.DataFrame(G)
    plays = pd.concat(P, ignore_index=True)
    if COLLEGE:
        plays = settle_names(plays)
    box = pd.concat(B, ignore_index=True)
    for c in ("passer_id", "rusher_id", "target_id", "passer", "rusher", "target", "run_dir", "e_team", "off", "def",
              "pen_team", "pen_type", "pen_status", "pen_player", "pen_player_id"):
        plays[c] = plays[c].astype("string")
    plays["deep"] = plays["deep"].astype("boolean")
    games.to_parquet(PROC / f"games_{season}.parquet", index=False)
    box.to_parquet(PROC / f"players_{season}.parquet", index=False)
    plays.to_parquet(out, index=False)
    stamp.write_text(str(PARSE_VERSION))
    return True


def load(kind: str, seasons) -> pd.DataFrame:
    fr = [pd.read_parquet(PROC / f"{kind}_{s}.parquet") for s in seasons if (PROC / f"{kind}_{s}.parquet").exists()]
    return pd.concat(fr, ignore_index=True) if fr else pd.DataFrame()


def exists(kind: str, season: int) -> bool:
    return Path(PROC / f"{kind}_{season}.parquet").exists()
