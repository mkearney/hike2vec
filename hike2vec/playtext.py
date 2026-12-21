"""Penalties, air yards and yards after catch from a game's play text.

NFL text follows the league's gamebook: "PENALTY on PIT-M.Iheanachor, Ineligible Downfield Pass, 5 yards, enforced at
JAX 36 - No Play." College text comes in three styles, depending on the season and who keeps the stats:

* to about 2015: "Southern Miss penalty 15 yard pass interference on John Doe accepted"
* 2016 on: "ALBANY Penalty, false start (Nic Ketter) to the Alban 38"
* NCAA stats crews: "PENALTY ODU pass interference (Hall, Geronda) 15 yards to the ODU25, NO PLAY." or "PENALTY LEH
  Holding on JABLONSKI, Christian enforced 10 yards from the VIL34 to the VIL44"

A play can name more than one penalty. The play's row keeps the first accepted one (or the first, if none was) and
the count. The text names teams by its own abbreviations ("HST" for Houston, "RIsld" for Rhode Island) or by school.
Each game's abbreviations are matched to its two teams from where plays end: a run that starts 30 yards from the goal
line, gains 8, and ends "to the UGA22" puts UGA on defense. Names that never show up in a spot are matched to the
closer of the two teams' names.

Yards after catch come from ESPN's own field (NFL, 2025 on), from NFL text that says "Pass 34, YAC 10" (a few percent
of 2009 to 2022 catches), or from the catch spot in stats-crew text ("caught at UGA18", "caught at the APB39"). Air
yards on a catch are the gain minus yards after catch, or the distance from the line of scrimmage to the catch spot.
Stats-crew text also says where an incomplete pass was thrown ("thrown to the UCF41"), which gives its air yards.
"""
from __future__ import annotations

import difflib
import re
import string
import unicodedata
from collections import Counter
from typing import Callable

import numpy as np
import pandas as pd

TYPE = r"[A-Za-z0-9][A-Za-z0-9/&'\-\. ]*?"
STATUS = {"declined": "declined", "offsetting": "offsetting", "off-setting": "offsetting"}
# NFL gamebook: "PENALTY on NYJ-M.Becton, False Start, 5 yards" / "Penalty on TB, Tripping, offsetting" /
# "PENALTY on LA-J.Karty, Kickoff Short of Landing Zone, placed at SF 40"
P_NFL = re.compile(r"PENALTY on ([A-Z]{2,3})(?:-([^,]+?))?, ([^,]+?), (?:(\d+) yards?|(declined)|(offsetting)|placed at)",
                   re.I)
# NCAA stats crews: "PENALTY ODU pass interference (Hall, Geronda) 15 yards" / "PENALTY FSU UNS: Unsportsmanlike Conduct
# declined" / "PENALTY ILL Tripping on JERESATY, Blake enforced 15 yards"
P_CREW = re.compile(r"PENALTY (?:Before the snap, )?([A-Z][A-Za-z0-9&\-]{0,9}) +(?:[A-Z]{3}: )?(" + TYPE + r")"
                    r"(?: on ([^()]+?))?(?: \(([^)]*)\))?(?: enforced(?: half the distance from the goal,)?)?"
                    r"\s+(?:(?:from the [A-Za-z0-9&]+ )?(\d+) yards?|(declined)|(offsetting|off-setting))")
# the same with no yards or result written: "PENALTY GT Offside (#7 D.Penson). NO PLAY"
P_CREW_BARE = re.compile(r"PENALTY ([A-Z][A-Za-z0-9&\-]{0,9}) +(?:[A-Z]{3}: )?(" + TYPE + r")(?: \(([^)]*)\))?(?=[.,]|\s*$)")
# ESPN, 2016 on: "ALBANY Penalty, false start (Nic Ketter) to the Alban 38" / "LSU Penalty, Offensive Holding (8 Yards)"
P_NEW = re.compile(r"([A-Z][A-Za-z&.'()\- ]*?) Penalty, (?:(?:[A-Z]{3}: )?(" + TYPE + r") )?\(([^)]*)\)"
                   r"(?: (declined|offsetting|off-setting))?")
# to about 2015: "Southern Miss penalty 15 yard pass interference on John Doe accepted" / "HARVARD penalty holding declined"
P_OLD = re.compile(r"([A-Z][A-Za-z&.'()\- ]*?) penalty (?:(-?\d+) yards? )?(" + TYPE + r")?(?: on ([^,]*?))?\s*"
                   r"(?:(off-setting|offsetting)\s*)?\.?\s*(accepted|declined)", re.I)
# Fouls only the offense (or only the defense) can commit. A game whose text calls a team "TSU" in "PENALTY TSU False
# Start" has TSU on offense, which names the team for its other penalties too.
BY_OFFENSE = {"False Start", "Intentional Grounding", "Illegal Formation", "Illegal Shift", "Illegal Motion",
              "Offensive Holding", "Offensive Pass Interference", "Ineligible Downfield Pass",
              "Ineligible Receiver Downfield On Pass", "Ineligible Downfield On Pass", "Illegal Forward Pass"}
BY_DEFENSE = {"Defensive Offside", "Offside Defense", "Offsides Defense", "Defensive Holding",
              "Defensive Pass Interference", "Roughing The Passer", "Neutral Zone Infraction", "Encroachment"}
PAREN_YDS = re.compile(r"^\s*-?(\d*)\s*Yards?\s*$", re.I)
NOT_PLAYER = re.compile(r"^(?:team|n/?a|-?\s*#?\s*)$", re.I)
JERSEY = re.compile(r"#\d+\s*")

SPOT = r"([A-Za-z&\-]{1,10}) ?(\d{1,2})\b"
END_SPOT = re.compile(r"(?<!thrown )\bto (?:the )?" + SPOT)
CATCH = re.compile(r"\b[Cc]aught (?:[a-z]+ ){0,2}?at (?:the )?(?:" + SPOT + r"|(50)\b)")
THROWN = re.compile(r"\bthrown to (?:the )?(?:" + SPOT + r"|(50)\b)")
YAC_TEXT = re.compile(r"\bPass (-?\d+), YAC (-?\d+)")


def _norm(x: str) -> str:
    x = unicodedata.normalize("NFKD", str(x)).encode("ascii", "ignore").decode()
    return re.sub(r"[^A-Z0-9&]", "", x.upper())


def abbr_map(plays: pd.DataFrame) -> dict[str, str]:
    """Text abbreviation -> team id, from where clean runs and passes end."""
    votes: Counter = Counter()
    yl = pd.to_numeric(plays["yl100"], errors="coerce")
    yds = pd.to_numeric(plays["yds"], errors="coerce")
    ok = plays["kind"].isin(["pass", "rush"]) & ~plays["penalty"] & ~plays["turnover"] & yl.notna() & yds.notna() & \
        plays["off"].notna() & plays["def"].notna()
    for t, y, g, o, d in zip(plays["text"][ok], yl[ok], yds[ok], plays["off"][ok], plays["def"][ok]):
        m = END_SPOT.search(t or "")
        if not m or m.group(1).lower() == "the":
            continue
        n, end = int(m.group(2)), y - g
        if n == 50 or not 0 < end < 100:
            continue
        if end == n:
            votes[(_norm(m.group(1)), d)] += 1
        elif end == 100 - n:
            votes[(_norm(m.group(1)), o)] += 1
    best: dict[str, tuple[int, str]] = {}
    for (a, team), v in votes.items():
        if v > best.get(a, (0, ""))[0]:
            best[a] = (v, team)
    return {a: team for a, (_, team) in best.items()}


class Teams:
    """Resolves a team as the play text names it to one of the game's two team ids."""

    def __init__(self, teams: dict[str, dict], amap: dict[str, str]):
        self.amap = dict(amap)
        self.names = {tid: {_norm(t.get(k)) for k in ("abbr", "location", "name", "nickname") if t.get(k)} - {""}
                      for tid, t in teams.items()}

    def _score(self, tok: str, cands: set[str]) -> float:
        best = 0.0
        for c in cands:
            if tok == c:
                return 1.0
            if len(c) >= 3 and (tok.endswith(c) or tok.startswith(c)):
                best = max(best, 0.9)
            elif len(tok) >= 3 and c.startswith(tok):      # "KAN": Kansas over Kansas State
                best = max(best, 0.8 + 0.2 * len(tok) / len(c))
            else:
                best = max(best, difflib.SequenceMatcher(None, tok, c).ratio())
        return best

    def __call__(self, token: str | None) -> str | None:
        words = str(token or "").split()
        tok = _norm(token or "")
        if not tok:
            return None
        if tok in self.amap:
            return self.amap[tok]
        # "Deondre Francois pass incomplete FLORIDA ST": the school is at the end, so try the last one to four words
        tails = [_norm(" ".join(words[-k:])) for k in range(1, min(4, len(words)) + 1)] or [tok]
        sc = sorted(((max(self._score(t, c) for t in tails if t), tid) for tid, c in self.names.items()), reverse=True)
        if sc and sc[0][0] >= 0.6 and (len(sc) == 1 or sc[0][0] > sc[1][0]):
            return sc[0][1]
        return None


def _player(x: str | None) -> str | None:
    if not x:
        return None
    x = JERSEY.sub("", x).strip().rstrip(".,")
    if not x or NOT_PLAYER.match(x) or PAREN_YDS.match(x) or len(x) > 40:
        return None
    return x


def _type(x: str | None) -> str | None:
    x = re.sub(r"\s+", " ", (x or "")).strip(" .,")
    return string.capwords(x.lower()) if x else None


def penalties(text: str) -> list[dict]:
    """Every penalty a play's text names, in order: team as written, player, type, yards, and status."""
    found: list[tuple[int, int, dict]] = []

    def add(m, d):
        if all(m.end() <= s or m.start() >= e for s, e, _ in found):
            found.append((m.start(), m.end(), d))
    for m in P_NFL.finditer(text):
        add(m, {"team": m.group(1), "player": _player(m.group(2)), "type": m.group(3),
                "yds": m.group(4), "status": "declined" if m.group(5) else "offsetting" if m.group(6) else "accepted"})
    for m in P_CREW.finditer(text):
        st = m.group(6) or m.group(7)
        add(m, {"team": m.group(1), "player": _player(m.group(3) or m.group(4)), "type": m.group(2),
                "yds": m.group(5), "status": STATUS.get(st.lower(), "accepted") if st else "accepted"})
    for m in P_CREW_BARE.finditer(text):
        add(m, {"team": m.group(1), "player": _player(m.group(3)), "type": m.group(2), "yds": None, "status": "accepted"})
    for m in P_NEW.finditer(text):
        par = m.group(3)
        y = PAREN_YDS.match(par)
        st = m.group(4)
        add(m, {"team": m.group(1), "player": None if y else _player(par), "type": m.group(2),
                "yds": (y.group(1) or None) if y else None, "status": STATUS.get(st.lower(), "accepted") if st else "accepted"})
    for m in P_OLD.finditer(text):
        st = "offsetting" if m.group(5) else m.group(6).lower()
        add(m, {"team": m.group(1), "player": _player(m.group(4)), "type": m.group(3), "yds": m.group(2), "status": st})
    out = []
    for _, _, d in sorted(found, key=lambda x: x[0]):
        y = d["yds"]
        d["yds"] = abs(int(y)) if y not in (None, "") and d["status"] == "accepted" else None
        d["type"] = _type(d["type"])
        out.append(d)
    return out


def _spot(abbr: str | None, n: str | None, fifty: str | None, off, de, teams: Teams):
    """A spot in the text ("UGA18") as yards from the offense's goal line, or None if its team can't be told."""
    if fifty or n == "50":
        return 50.0
    if not abbr or abbr.lower() == "the":
        return None
    t = teams(abbr)
    return float(n) if t == de else 100.0 - float(n) if t == off else None


def add_details(plays: pd.DataFrame, teams: dict[str, dict],
                lookup: Callable[[str | None, str | None], str | None]) -> pd.DataFrame:
    """Add penalty columns (pen_n, pen_team, pen_type, pen_yds, pen_status, pen_player, pen_player_id) and fill
    yac and air_yds. `plays` comes with ESPN's own yards after catch in "yac" and penalty details in "_pd";
    `lookup(team_id, name)` finds a player's athlete id."""
    T = Teams(teams, abbr_map(plays))
    texts = plays["text"].fillna("").tolist()
    pen_lists = [penalties(t) if "enalt" in t or "ENALT" in t else [] for t in texts]
    votes: Counter = Counter()
    scrim = plays["kind"].isin(["pass", "rush", "penalty"]) & plays["down"].notna()
    for pens, ok, off, de in zip(pen_lists, scrim, plays["off"], plays["def"]):
        for p in pens if ok else []:
            side = off if p["type"] in BY_OFFENSE else de if p["type"] in BY_DEFENSE else None
            if side and T(p["team"]) is None:
                votes[(_norm(p["team"]), side)] += 1
    for (tok, side), v in sorted(votes.items(), key=lambda x: -x[1]):
        T.amap.setdefault(tok, side)
    cols: dict[str, list] = {k: [] for k in ("pen_n", "pen_team", "pen_type", "pen_yds", "pen_status", "pen_player",
                                             "pen_player_id", "yac", "air_yds")}
    yl = pd.to_numeric(plays["yl100"], errors="coerce").to_numpy(float)
    gain = pd.to_numeric(plays["yds"], errors="coerce").to_numpy(float)
    rows = zip(plays["text"], plays["kind"], plays["complete"], plays["no_play"], plays["off"], plays["def"],
               plays["yac"], plays["_pd"])
    for i, (text, kind, complete, no_play, off, de, espn_yac, pd_) in enumerate(rows):
        text = text or ""
        pens = pen_lists[i]
        main = next((p for p in pens if p["status"] == "accepted"), pens[0] if pens else None)
        pd_ = pd_ if isinstance(pd_, dict) else None
        team = pid = None
        if main:
            team = T(main["team"])
            pid = lookup(team, main["player"]) if team and main["player"] else None
            if not team and main["player"]:          # the player's roster tells us the team
                for t in (off, de):
                    pid = lookup(t, main["player"]) if t else None
                    if pid:
                        team = t
                        break
            if pd_ and main["yds"] is None and main["status"] == "accepted":
                main["yds"] = pd_.get("yds")
            # a play that is only the penalty gains exactly its yards (checked on every 2016 game that writes both)
            if main["yds"] is None and main["status"] == "accepted" and kind == "penalty" and not np.isnan(gain[i]) \
                    and sum(p["status"] == "accepted" for p in pens) == 1:
                main["yds"] = abs(int(gain[i]))
        elif pd_:
            main = {"type": _type(pd_.get("type")), "yds": pd_.get("yds"), "status": pd_.get("status"), "player": None}
        cols["pen_n"].append(len(pens) or (1 if main else 0))
        cols["pen_team"].append(team)
        cols["pen_type"].append(main["type"] if main else None)
        cols["pen_yds"].append(main["yds"] if main else None)
        cols["pen_status"].append(main["status"] if main else None)
        cols["pen_player"].append(main["player"] if main else None)
        cols["pen_player_id"].append(pid)

        yac = air = np.nan
        is_pass = kind == "pass" and not no_play
        if is_pass and complete:
            if espn_yac is not None and not pd.isna(espn_yac):
                yac = float(espn_yac)
                air = gain[i] - yac
            else:
                m = YAC_TEXT.search(text)
                if m:
                    air, yac = float(m.group(1)), float(m.group(2))
                else:
                    m = CATCH.search(text)
                    s = _spot(m.group(1), m.group(2), m.group(3), off, de, T) if m else None
                    if s is not None and not np.isnan(yl[i]):
                        air = yl[i] - s
                        yac = gain[i] - air if not (main and main["status"] == "accepted") else np.nan
        elif is_pass and "thrown to" in text and "sacked" not in text:
            m = THROWN.search(text)
            s = _spot(m.group(1), m.group(2), m.group(3), off, de, T) if m else None
            if s is not None and not np.isnan(yl[i]):
                air = yl[i] - s
        if not np.isnan(air) and not -25 <= air <= (yl[i] if not np.isnan(yl[i]) else 100) + 5:
            yac = air = np.nan                       # a spot read from the wrong team
        cols["yac"].append(yac)
        cols["air_yds"].append(air)
    out = plays.drop(columns=["_pd"])
    for k, v in cols.items():
        out[k] = v
    return out
