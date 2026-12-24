"""ESPN's public football API (NFL or college): the schedule (scoreboard by week) and one compact summary per finished
game. For college football, also Division I membership (FBS or FCS, and the conference) from the standings.

A game summary from ESPN is about 0.5 MB, mostly news, video and logos. Only what the models use is kept on disk
(gzip JSON, about 20 KB a game): teams and score, venue, the box score, every play with its down, distance and field
position, wall-clock time, yards after catch and penalty details, the closing line from pickcenter, and the injury report.
"""
from __future__ import annotations

import datetime as dt
from concurrent.futures import ThreadPoolExecutor

import requests

from .config import CFB_GROUPS, COLLEGE, ESPN_BASE, ESPN_SLUG, RAW, current_season, regular_weeks
from .http import cached_json, get_json, read_gz, write_gz

# The compact summary's format. 2 added each play's wall-clock time ("wc"), yards after catch ("yac") and ESPN's
# penalty details ("pd"). 3 added the yard line ("yardLine", counted from the home team's goal line) to the end of each
# play's start and end, because ESPN's distance to the end zone is wrong on many NFL plays (parse.spot). A summary
# saved in an older format is fetched again (upgrade_summaries).
COMPACT_VERSION = 3
# The first season worth fetching again. The yard line fixes field goals back to 2008 in the NFL. In college it only
# fills blank spots, which start in 2014. So do the wall-clock times that version 2 added.
UPGRADE_FROM = 2014 if COLLEGE else 2008
# Old-format summaries fetched again per run, so the one-time upgrade of every season fits in a few daily runs.
UPGRADE_PER_RUN = 2500

# A game this many plays short of its box score asks the core API for a fuller list (fill_plays).
FILL_FROM = 8

# postseason week numbers on ESPN: 1 wild card, 2 divisional, 3 conference championships, 4 Pro Bowl, 5 Super Bowl. The
# 2008 season's Super Bowl is filed under week 4, and that season's Pro Bowl isn't listed.
POST_ROUND = {1: "Wild Card", 2: "Divisional", 3: "Conference", 4: "Super Bowl", 5: "Super Bowl"}

# Most of the FCS played its 2020 season in the spring of 2021. ESPN files it under season types of its own: 5 for the
# regular season's weeks, then 3, 6, and 4 for the playoffs. Here those games are weeks 21 and up of the 2020 season, in
# order of date, after everything played in the fall.
SPRING_SEASON = 2020
SPRING_WEEKS = [(5, w, "81") for w in range(2, 12)] + [(6, 1, "81"), (4, 1, "81")]
SPRING_START = dt.date(2021, 2, 8)


def cfb_round(note: str | None, stype) -> str | None:
    """College postseason round from ESPN's game note ("College Football Playoff Semifinal at the ...")."""
    n = note.lower() if isinstance(note, str) else ""
    if "college football playoff" in n or "cfp" in n:
        for k, v in (("first round", "CFP First Round"), ("quarterfinal", "CFP Quarterfinal"), ("semifinal", "CFP Semifinal"),
                     ("championship", "CFP Championship")):
            if k in n:
                return v
    if "bcs national championship" in n or (stype == 3 and "national championship" in n and "fcs" not in n):
        return "CFP Championship"
    if "fcs" in n and ("championship" in n or "playoff" in n):
        return "FCS Playoffs"
    if stype == 3:
        return "Bowl"
    if "championship" in n:
        return "Conference Championship"
    return None


def round_of(stype, week, note=None) -> str | None:
    if COLLEGE:
        return cfb_round(note, stype)
    return POST_ROUND.get(week) if stype == 3 else None


def _week_url(season: int, stype: int, week: int, group: str | None = None) -> str:
    g = f"&groups={group}" if group else ""
    return f"{ESPN_BASE}/scoreboard?dates={season}&seasontype={stype}&week={week}{g}&limit=300"


def _event_row(e: dict, season: int, stype: int, week: int) -> dict | None:
    if not e.get("competitions"):
        return None
    c = e["competitions"][0]
    comp = {x.get("homeAway"): x for x in c.get("competitors", [])}
    if "home" not in comp or "away" not in comp:
        return None
    h, a = comp["home"], comp["away"]
    st = c.get("status", e.get("status", {})).get("type", {})
    v = c.get("venue") or {}
    addr = v.get("address") or {}

    def sc(x):
        try:
            return int(float(x.get("score")))
        except (TypeError, ValueError):
            return None
    line = {"home_line": None, "total_line": None, "line_provider": None}
    for od in c.get("odds") or []:
        sp, det = od.get("spread"), od.get("details")
        if sp is None and not det:
            continue
        try:
            if det and det.upper() not in ("EVEN", "PK", "OFF"):
                fav, pts = det.split()[0], abs(float(det.split()[-1]))
                sp = -pts if fav == h["team"].get("abbreviation") else pts if fav == a["team"].get("abbreviation") else sp
            elif det:
                sp = 0.0
        except (ValueError, IndexError):
            pass
        line = {"home_line": sp, "total_line": od.get("overUnder"), "line_provider": (od.get("provider") or {}).get("name")}
        break
    notes = [x.get("headline") for x in c.get("notes") or [] if x.get("headline")]
    return {**line, "event_id": str(e["id"]), "season": season, "stype": stype, "week": week,
            "note": notes[0] if notes else None,
            "home_conf": str(h["team"].get("conferenceId")) if h["team"].get("conferenceId") else None,
            "away_conf": str(a["team"].get("conferenceId")) if a["team"].get("conferenceId") else None,
            "date": e.get("date"), "status": st.get("name"), "completed": bool(st.get("completed")),
            "home_id": str(h["team"]["id"]), "away_id": str(a["team"]["id"]),
            "home_abbr": h["team"].get("abbreviation"), "away_abbr": a["team"].get("abbreviation"),
            "home_pts": sc(h), "away_pts": sc(a), "neutral": bool(c.get("neutralSite")),
            "venue": v.get("fullName"), "city": addr.get("city"), "state": addr.get("state"),
            "country": addr.get("country"), "indoor": v.get("indoor")}


def schedule(season: int, refresh: bool | None = None) -> list[dict]:
    """Every regular-season and postseason game of a season (preseason and the Pro Bowl skipped). College: every
    game on the FBS and FCS scoreboards (all of ESPN's postseason sits in its "week 1"), and the spring 2021 FCS season
    as part of 2020."""
    if refresh is None:
        refresh = season >= current_season()
    if COLLEGE:
        weeks = [(2, w, g) for g in CFB_GROUPS for w in range(1, regular_weeks(season) + 1)] + [(3, 1, g) for g in CFB_GROUPS]
        weeks += SPRING_WEEKS if season == SPRING_SEASON else []
    else:
        weeks = ([(2, w, None) for w in range(1, regular_weeks(season) + 1)]
                 + [(3, w, None) for w in (1, 2, 3, 4 if season == 2008 else 5)])

    def one(sw):
        stype, week, group = sw
        path = RAW / "scoreboard" / str(season) / f"{stype}-{week:02d}{'-' + group if group else ''}.json.gz"
        try:
            d = cached_json(_week_url(season, stype, week, group), path, refresh=refresh)
        except Exception as e:
            print(f"  scoreboard {season} {stype}/{week}: {e}")
            return []
        return [r for r in (_event_row(e, season, stype, week) for e in d.get("events", [])) if r]
    with ThreadPoolExecutor(6) as ex:
        rows = [r for rs in ex.map(one, weeks) for r in rs]
    seen, out = set(), []
    for r in rows:
        if r["event_id"] not in seen:
            seen.add(r["event_id"])
            out.append(_spring(r) if COLLEGE and season == SPRING_SEASON else r)
    return out


def _spring(r: dict) -> dict:
    """A game of the spring 2021 season becomes a regular-season week from 21 on; other games stay as they are."""
    day = dt.date.fromisoformat(str(r["date"])[:10])
    return {**r, "stype": 2, "week": 21 + (day - SPRING_START).days // 7} if day >= SPRING_START else r


# ------------------------------------------------------------------ compact summaries
def _tid(x: dict | None) -> str:
    """A team's id: listed outright in a summary, or as a link in the core API."""
    x = x or {}
    return str(x.get("id") or (x["$ref"].split("/teams/")[-1].split("?")[0] if "/teams/" in x.get("$ref", "") else None))


def _play(p: dict, drive: int, team: str, result: str | None) -> dict:
    """One play in the compact format. ``drive`` numbers the game's drives, and ``team`` and ``result`` are that drive's."""
    s, e = p.get("start") or {}, p.get("end") or {}
    extra = {}
    if p.get("wallclock"):
        extra["wc"] = p["wallclock"]
    if p.get("yardsAfterCatch") is not None:
        extra["yac"] = p["yardsAfterCatch"]
    pen = p.get("penalty")
    if pen:
        extra["pd"] = {"type": (pen.get("type") or {}).get("text"), "yds": pen.get("yards"),
                       "status": (pen.get("status") or {}).get("slug")}
    return {"d": drive, "dt": team, "dr": result,
            "seq": p.get("sequenceNumber"), "type": (p.get("type") or {}).get("id"),
            "ttext": (p.get("type") or {}).get("text"), "text": p.get("text"),
            "q": (p.get("period") or {}).get("number"), "clk": (p.get("clock") or {}).get("displayValue"),
            "hs": p.get("homeScore"), "as": p.get("awayScore"), "score": p.get("scoringPlay"),
            "sv": p.get("scoreValue"), "yds": p.get("statYardage"), "pen": p.get("isPenalty"),
            "to": p.get("isTurnover"),
            "s": [s.get("down"), s.get("distance"), s.get("yardsToEndzone"), _tid(s.get("team")), s.get("yardLine")],
            "e": [e.get("down"), e.get("distance"), e.get("yardsToEndzone"), _tid(e.get("team")), e.get("yardLine")],
            **extra}


# passes (by result), sacks, runs, and fumbles: the plays a box score counts
SCRIMMAGE_T = {"5", "68", "24", "3", "4", "6", "7", "26", "36", "51", "63", "67", "9", "29", "39"}


def missing_plays(c: dict) -> int:
    """How many of the box score's passes and runs a compact summary's plays don't have. A game with no team box score
    is short a typical game's worth when it has no plays."""
    want = 0
    for t in c.get("box_teams") or []:
        st = t.get("stats") or {}
        try:
            want += int(str(st["completionAttempts"]).replace("-", "/").split("/")[-1]) + int(st["rushingAttempts"])
        except (KeyError, ValueError):
            pass
    have = sum(str(p.get("type")) in SCRIMMAGE_T for p in c.get("plays") or [])
    return (want or (0 if c.get("plays") else 130)) - have


def core_plays(event_id: str) -> list[dict]:
    """A game's plays from ESPN's core API, in the compact format. Some games have their full play list only there.
    A few list the whole game several times over, so a repeat of the same quarter, clock, and text is dropped."""
    out, seen, drives, page, pages = [], set(), {}, 1, 1
    while page <= pages:
        d = get_json(f"https://sports.core.api.espn.com/v2/sports/football/leagues/{ESPN_SLUG}/events/{event_id}"
                     f"/competitions/{event_id}/plays?limit=1000&page={page}")
        pages = int(d.get("pageCount") or 1)
        page += 1
        for p in d.get("items") or []:
            key = ((p.get("period") or {}).get("number"), (p.get("clock") or {}).get("displayValue"), p.get("text"))
            if key in seen:
                continue
            seen.add(key)
            off = next((str(t["id"]) for t in p.get("teamParticipants") or [] if t.get("type") == "offense"), _tid(p.get("team")))
            out.append(_play(p, drives.setdefault((p.get("drive") or {}).get("$ref"), len(drives)), off, None))
    return out


def fill_plays(c: dict) -> dict:
    """If a finished game's summary is short on plays (FILL_FROM or more), use the core API's list when it has more."""
    gap = missing_plays(c)
    if gap >= FILL_FROM:
        try:
            plays = core_plays(c["id"])
        except requests.HTTPError:        # no list for this game
            plays = []
        if missing_plays({**c, "plays": plays}) < gap:
            c["plays"] = plays
    return c


def _compact(js: dict) -> dict:
    hdr = js.get("header", {})
    comp = (hdr.get("competitions") or [{}])[0]
    teams = []
    for x in comp.get("competitors", []):
        t = x.get("team", {})
        logos = t.get("logos") or []
        teams.append({"id": str(t.get("id")), "homeAway": x.get("homeAway"), "abbr": t.get("abbreviation"),
                      "name": t.get("displayName"), "nickname": t.get("name") or t.get("nickname"),
                      "location": t.get("location"), "color": t.get("color"), "alt": t.get("alternateColor"),
                      "logo": logos[0]["href"] if logos else None, "score": x.get("score"),
                      "linescores": [ls.get("displayValue") for ls in x.get("linescores", [])]})
    box = js.get("boxscore", {})
    bteams = [{"id": str(t["team"]["id"]),
               "stats": {s["name"]: s.get("displayValue") for s in t.get("statistics", [])}} for t in box.get("teams", [])]
    bplayers = []
    for t in box.get("players", []):
        for cat in t.get("statistics", []):
            bplayers.append({"team": str(t["team"]["id"]), "cat": cat.get("name"), "keys": cat.get("keys") or cat.get("labels"),
                             "athletes": [{"id": str(a["athlete"].get("id")), "name": a["athlete"].get("displayName"),
                                           "short": a["athlete"].get("shortName"), "jersey": a["athlete"].get("jersey"),
                                           "stats": a.get("stats")} for a in cat.get("athletes", [])]})
    plays = [_play(p, di, str((drv.get("team") or {}).get("id")), drv.get("result") or drv.get("displayResult"))
             for di, drv in enumerate((js.get("drives") or {}).get("previous", []) or []) for p in drv.get("plays", [])]
    line = {}
    for pc in js.get("pickcenter") or []:
        sp, ou = pc.get("spread"), pc.get("overUnder")
        if sp is None and ou is None:
            continue
        line = {"provider": (pc.get("provider") or {}).get("name"), "spread": sp, "total": ou,
                "details": pc.get("details"),
                "home_ml": (pc.get("homeTeamOdds") or {}).get("moneyLine"),
                "away_ml": (pc.get("awayTeamOdds") or {}).get("moneyLine")}
        break
    gi = js.get("gameInfo", {})
    v = gi.get("venue", {})
    inj = []
    for t in js.get("injuries") or []:
        for i in t.get("injuries", []):
            a = i.get("athlete") or {}
            inj.append({"team": str((t.get("team") or {}).get("id")), "id": str(a.get("id")), "name": a.get("displayName"),
                        "pos": (a.get("position") or {}).get("abbreviation"), "status": i.get("status")})
    return {"cv": COMPACT_VERSION, "id": str(hdr.get("id") or comp.get("id")), "date": comp.get("date"), "neutral": comp.get("neutralSite"),
            "season": (hdr.get("season") or {}).get("year"), "stype": (hdr.get("season") or {}).get("type"),
            "week": hdr.get("week"), "teams": teams, "box_teams": bteams, "box_players": bplayers, "plays": plays,
            "line": line, "venue": {"name": v.get("fullName"), "city": (v.get("address") or {}).get("city"),
                                    "state": (v.get("address") or {}).get("state"), "grass": v.get("grass")},
            "weather": gi.get("weather"), "attendance": gi.get("attendance"), "injuries": inj}


def summary_path(season: int, event_id: str):
    return RAW / "summaries" / str(season) / f"{event_id}.json.gz"


def summary(season: int, event_id: str, refresh: bool = False) -> dict:
    p = summary_path(season, event_id)
    if p.exists() and not refresh:
        return read_gz(p)
    c = fill_plays(_compact(get_json(f"{ESPN_BASE}/summary?event={event_id}")))
    write_gz(p, c)
    return c


def fetch_summaries(events: list[dict], workers: int = 6) -> int:
    """Download the compact summary of every finished game not yet on disk, and again for games that ended in the
    last 36 hours (stat corrections). Returns how many were fetched."""
    now = now_utc()

    def recent(e):
        try:
            kick = dt.datetime.fromisoformat(str(e["date"]).replace("Z", "+00:00"))
        except ValueError:
            return False
        return now - kick < dt.timedelta(hours=36)
    todo = [e for e in events if e["completed"] and (not summary_path(e["season"], e["event_id"]).exists() or recent(e))]
    if not todo:
        return 0

    def one(e):
        try:
            summary(e["season"], e["event_id"], refresh=True)
            return 1
        except Exception as ex:
            print(f"  summary {e['event_id']}: {ex}")
            return 0
    with ThreadPoolExecutor(workers) as ex:
        n = sum(ex.map(one, todo))
    return n


def _upgraded_marker(season: int):
    return RAW / "summaries" / str(season) / f".cv{COMPACT_VERSION}"


def upgrade_summaries(season: int, budget: int, workers: int = 6) -> int:
    """Fetch again, up to `budget` of them, the season's summaries saved in an older compact format, so old games gain
    the play fields added since. Only the plays are replaced: for an old game ESPN now serves today's injury report,
    and the box score and line stay as first saved. If ESPN now has fewer plays for a game than the copy on disk, or no
    longer serves it, the old plays are kept. A game short on plays also tries the core API (fill_plays). A marker file
    records a season with none left, so later runs skip the scan. Returns how many summaries were fetched."""
    sdir = RAW / "summaries" / str(season)
    if season < UPGRADE_FROM or budget <= 0 or not sdir.is_dir() or _upgraded_marker(season).exists():
        return 0
    stale = [f for f in sorted(sdir.glob("*.json.gz")) if read_gz(f).get("cv", 1) < COMPACT_VERSION]
    todo = stale[:budget]

    def one(path) -> int:
        old = read_gz(path)
        try:
            plays = _compact(get_json(f"{ESPN_BASE}/summary?event={old['id']}"))["plays"]
        except requests.HTTPError:            # gone for good (404 and the like): keep the old copy, don't ask again
            plays = []
        except Exception as ex:               # a network hiccup: try again next run
            print(f"  upgrade {old.get('id')}: {ex}")
            return 0
        if len(plays) >= len(old.get("plays") or []):
            old["plays"] = plays
        old = fill_plays(old)
        old["cv"] = COMPACT_VERSION
        write_gz(path, old)
        return 1
    with ThreadPoolExecutor(workers) as ex:
        n = sum(ex.map(one, todo))
    if n == len(stale):
        _upgraded_marker(season).write_text("")
    return n


def injuries() -> list[dict]:
    """ESPN's current league-wide injury report (status per player: Out, Doubtful, Questionable, IR...)."""
    try:
        d = get_json(f"{ESPN_BASE}/injuries")
    except Exception as e:
        print(f"  injuries: {e}")
        return []
    out = []
    for t in d.get("injuries", []):
        tid = str(t.get("id"))
        for i in t.get("injuries", []):
            a = i.get("athlete") or {}
            out.append({"team_id": tid, "id": str(((a.get("links") or [{}])[0].get("href") or "").split("/id/")[-1].split("/")[0])
                        if not a.get("id") else str(a.get("id")),
                        "name": a.get("displayName"), "pos": (a.get("position") or {}).get("abbreviation"),
                        "status": i.get("status"), "detail": i.get("shortComment") or i.get("longComment"),
                        "date": i.get("date")})
    return out


def depth_qbs(team_ids: list[str], season: int) -> dict[str, list[dict]]:
    """Each team's quarterbacks in depth-chart order (the starter first), from ESPN's depth chart."""
    def one(tid):
        try:
            d = get_json(f"https://sports.core.api.espn.com/v2/sports/football/leagues/{ESPN_SLUG}/seasons/{season}/teams/{tid}/depthcharts")
        except Exception:
            return tid, None
        for chart in d.get("items", []):
            pos = (chart.get("positions") or {}).get("qb")
            if not pos:
                continue
            ath = []
            for a in sorted(pos.get("athletes", []), key=lambda x: x.get("rank", 99)):
                ref = (a.get("athlete") or {}).get("$ref", "")
                aid = ref.split("/athletes/")[-1].split("?")[0] if "/athletes/" in ref else None
                if aid:
                    ath.append({"id": aid, "rank": a.get("rank")})
            if ath:
                return tid, ath
        return tid, None
    with ThreadPoolExecutor(6) as ex:
        return {t: a for t, a in ex.map(one, team_ids) if a}


def now_utc() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def rosters(team_ids: list[str]) -> list[dict]:
    """Current rosters: every player's position, jersey, age, experience, size, college and status."""
    out = []

    def one(tid):
        try:
            # without a limit ESPN stops at 100 players, which cuts off most college rosters (110 to 130)
            d = get_json(f"{ESPN_BASE}/teams/{tid}/roster?limit=200")
        except Exception as e:
            print(f"  roster {tid}: {e}")
            return []
        rows = []
        for grp in d.get("athletes", []):
            for a in grp.get("items", []):
                rows.append({"team_id": str(tid), "id": str(a.get("id")), "name": a.get("displayName"),
                             "pos": (a.get("position") or {}).get("abbreviation"), "unit": grp.get("position"),
                             "jersey": a.get("jersey"), "age": a.get("age"),
                             "exp": (a.get("experience") or {}).get("years"), "height": a.get("displayHeight"),
                             "weight": a.get("displayWeight"), "college": (a.get("college") or {}).get("name"),
                             "headshot": (a.get("headshot") or {}).get("href"),
                             "status": (a.get("status") or {}).get("name")})
        return rows
    with ThreadPoolExecutor(6) as ex:
        for rows in ex.map(one, team_ids):
            out.extend(rows)
    return out


# ------------------------------------------------------------------ college: Division I membership
CONF_NAME = {"FBS Indep.": "Independent", "FCS Indep.": "Independent", "American": "American", "CUSA": "Conference USA"}


def members(season: int, refresh: bool | None = None) -> dict[str, dict]:
    """Every Division I team of a season: ESPN team id -> {"level": FBS/FCS, "conf_id", "conf"}, from ESPN's standings.
    ESPN files the old WAC (an FBS conference through 2012) under FCS for some seasons; that is put right here."""
    if refresh is None:
        refresh = season >= current_season()
    out: dict[str, dict] = {}
    for group, level in CFB_GROUPS.items():
        url = f"https://site.api.espn.com/apis/v2/sports/football/{ESPN_SLUG}/standings?season={season}&group={group}"
        try:
            d = cached_json(url, RAW / "standings" / f"{season}-{group}.json.gz", refresh=refresh)
        except Exception as e:
            print(f"  standings {season}/{group}: {e}")
            continue
        for conf in d.get("children", []):
            cid = str(conf.get("id"))
            name = conf.get("shortName") or conf.get("name") or conf.get("abbreviation")
            lvl = "FBS" if (cid == "16" and season <= 2012) else level
            entries = list((conf.get("standings") or {}).get("entries", []))
            for sub in conf.get("children", []):          # conferences with divisions
                entries += (sub.get("standings") or {}).get("entries", [])
            for e in entries:
                tid = str((e.get("team") or {}).get("id"))
                if tid and tid != "None":
                    out[tid] = {"level": lvl, "conf_id": cid, "conf": CONF_NAME.get(name, name)}
    if season == SPRING_SEASON:     # ESPN's standings leave out seven Missouri Valley teams that played in the spring
        before, after = members(season - 1, refresh=False), members(season + 1, refresh=False)
        out = {t: m for t, m in before.items() if t in after} | out
    return out
