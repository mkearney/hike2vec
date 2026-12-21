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
from pathlib import Path

import numpy as np
import pandas as pd

from .config import COLLEGE, PROC, RAW, current_season
from .espn import round_of
from .http import read_gz
from .playtext import add_details

# Raise when a parsing fix changes tables already on disk. 2: home-team punt spots (fix_punt_spots). 3: wall-clock
# time, penalties, air yards and yards after catch.
PARSE_VERSION = 3

PASS_T = {"24", "3", "67", "7", "26", "36", "80", "51"}
RUSH_T = {"5", "68"}
FUMBLE_T = {"9", "29", "39"}
SPECIAL_T = {"52", "53", "12", "32", "34", "59", "60", "17", "18", "37", "38", "30", "57", "61", "62", "40"}
NONPLAY_T = {"2", "21", "65", "66", "74", "75", "70", "79", "0", "41", "43"}

NAME = r"[A-Z][A-Za-z]{0,3}\.\s?[A-Z][A-Za-z'\-]+(?:\.?\s?(?:[A-Z][A-Za-z'\-]+|II|III|IV))*"
LEAD = re.compile(r"^(?:\s*\([^)]*\)\s*)+")
RE_ACTOR = re.compile(rf"^({NAME})\s+(pass|sacked|scrambles|up the middle|left|right|rush|for|to|kneels|spiked|"
                      rf"FUMBLES|Aborted|steps|ran|runs|middle|end)")
RE_TARGET = re.compile(rf"pass (?:incomplete )?(?:(?:short|deep) )?(?:(?:left|middle|right) )?(?:intended for |to )({NAME})")
RE_DEPTH = re.compile(r"pass (?:incomplete |complete )?(short|deep)")
RE_DIR = re.compile(r"(left end|left tackle|left guard|up the middle|right guard|right tackle|right end)")
RE_TD_PASS = re.compile(r"^([A-Z][\w'.\- ]+?) [Pp]ass [Ff]rom ([A-Z][\w'.\- ]+?) for ")
RE_TD_RUSH = re.compile(r"^([A-Z][\w'.\- ]+?) \d+ Yd (?:Rush|Run)")
NOISE = re.compile(r"(?:[A-Z][\w.'\- ]+? reported in as eligible[^.]*\.|Direct snap to [^.]+\.|"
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
C_INITIAL = re.compile(r"^[A-Z][A-Za-z]?\.\s?[A-Z]")
NAME_INITIAL = re.compile(r"^[A-Z][A-Za-z]{0,3}\.\s?[A-Z]")    # "A.St. Brown", "Aa.Rodgers": a box-score short name
C_LASTFIRST = re.compile(r"^([A-Z][\w'\-]+(?: (?:Jr\.|Sr\.|II|III|IV|[A-Z][\w'\-]+))*), ([A-Z][\w'.\-]+(?: [A-Z][\w'.\-]+)*)$")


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


def _key_last(s: str) -> str:
    return re.sub(r"[^a-z]", "", SUFFIX.sub("", s.lower()))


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
    """Tidy a college name from play text: "Becht, Rocco" -> "Rocco Becht"; drop trailing punctuation."""
    if not x:
        return None
    x = x.strip().rstrip(".,")
    m = C_LASTFIRST.match(x)
    if m:
        x = f"{m.group(2)} {m.group(1)}"
    if not x or not x[0].isupper() or len(x) > 40 or x.lower().startswith(("team", "penalty")):
        return None
    return x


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


class Roster:
    """Name -> ESPN athlete id for one team, built from box scores (game first, then the whole season)."""

    def __init__(self):
        self.by_last: dict[str, list[tuple[str, str]]] = {}

    def add(self, display: str, aid: str):
        f, last = name_key(display)
        lst = self.by_last.setdefault(last, [])
        if (f, aid) not in lst:
            lst.append((f, aid))

    def find_full(self, display: str | None):
        if not display:
            return None
        f, last = name_key(display)
        c = self.by_last.get(last, [])
        hit = [aid for ff, aid in c if ff == f] or [aid for ff, aid in c if ff[:1] == f[:1]]
        return hit[0] if hit else None

    def find(self, abbr: str | None):
        if not abbr:
            return None
        ini, last = text_key(abbr)
        c = self.by_last.get(last, [])
        hit = [aid for f, aid in c if f.startswith(ini)]
        if len(set(hit)) == 1:
            return hit[0]
        if len(c) == 1 and not hit:
            return None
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
    for i, p in enumerate(js.get("plays", [])):
        typ = str(p.get("type"))
        s, e = p.get("s") or [None] * 4, p.get("e") or [None] * 4
        hs, as_ = p.get("hs"), p.get("as")
        hs = prev_h if hs is None else hs
        as_ = prev_a if as_ is None else as_
        dh, da = hs - prev_h, as_ - prev_a
        prev_h, prev_a = hs, as_
        text = p.get("text") or ""
        body = text.split("REVERSED.", 1)[-1] if "REVERSED." in text else text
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
        off = str(s[3]) if s[3] not in (None, "None") else (p.get("dt") or None)
        off = off if off in (h["id"], a["id"]) else None
        de = (a["id"] if off == h["id"] else h["id"]) if off else None
        R = rosters.get(off) if off else None
        if COLLEGE:
            passer, rusher, tgt = college_actors(body, kind)
            look = lambda nm: (R.find if C_INITIAL.match(nm) else R.find_full)(nm) if R and nm else None  # noqa: E731
        else:
            actor = RE_ACTOR.match(body)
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
            if full:
                passer, rusher, tgt = full.get("passer"), full.get("rusher"), full.get("target")
            look = lambda nm: (R.find_full if full else R.find)(nm) if R and nm else None  # noqa: E731
        dep = RE_DEPTH.search(body)
        dirm = RE_DIR.search(body) if kind == "rush" else None
        rows.append({
            "event_id": gid, "i": i, "drive": p.get("d"), "type": typ, "kind": kind, "q": p.get("q"),
            "clock": _clock(p.get("clk")), "off": off, "def": de,
            "down": s[0], "togo": s[1], "yl100": s[2], "e_down": e[0], "e_togo": e[1], "e_yl100": e[2],
            "e_team": str(e[3]) if e[3] not in (None, "None") else None,
            "yds": p.get("yds"), "hs": hs, "as": as_, "dh": dh, "da": da, "scoring": bool(p.get("score")),
            "turnover": bool(p.get("to")), "penalty": bool(p.get("pen")) or "penalty" in low,
            "no_play": "no play" in low, "sack": typ in ("7", "80") or "sacked" in low,
            "scramble": "scrambles" in low, "interception": "intercepted" in low,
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
        plays = fix_punt_spots(plays, h["id"])
        plays["wallclock"] = pd.to_datetime(plays["wallclock"], utc=True, errors="coerce")

        def find(team: str | None, name: str | None) -> str | None:
            R = rosters.get(team) if team else None
            nm = (_cname(name) or name) if name else None
            if not R or not nm:
                return None
            return (R.find if re.match(NAME_INITIAL, nm) else R.find_full)(nm)
        plays = add_details(plays, {h["id"]: h, a["id"]: a}, find)
    return game, plays, box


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
