"""Live updates: is there a final the site doesn't have yet, and are games still going?

GitHub's scheduled workflows are best-effort (a new repo's 10-minute cron can go hours without firing), so the live
workflow doesn't rely on its schedule alone:

* ``python -m hike2vec watch [minutes]`` polls ESPN's scoreboard every minute while games are in progress or kick off
  within two hours, and exits 0 as soon as a game has ended that the site doesn't have, or a game kicks off within
  the hour with a forecast made before the last injury news (``pregame_due``). It exits 1 if nothing is due when it
  stops: no games near, or time is up. The workflow then refreshes, commits and deploys.
* ``python -m hike2vec active [minutes]`` exits 0 if a game is in progress or kicks off within that many minutes.
  At the end of every live run the workflow uses it to start its own next run, so one cron firing carries the
  updates through a whole slate of games.
* ``python -m hike2vec check`` is a single look (exit 0 = new finals).

All three look at every league (NFL and Division I college) unless a league flag is given (``--nfl``, ``--cfb``).
``watch`` and ``check`` print the leagues with new finals on their last line ("leagues: nfl cfb") and, inside GitHub
Actions, also write them to the step output ``leagues``. A college final only counts when both teams are rated on the
site, so a game against a team outside Division I never triggers a refresh.

Only the standard library is used, so none of this needs the dependencies installed.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LEAGUES = ("nfl", "cfb")
SLUG = {"nfl": "nfl", "cfb": "college-football"}
GROUPS = {"nfl": [None], "cfb": ["80", "81"]}       # college: FBS and FCS scoreboards
NFL_TEAMS = {str(i) for i in range(1, 31)} | {"33", "34"}   # ESPN ids of the 32 clubs (Pro Bowl teams excluded)
POLL_SECONDS = 60


def leagues_from_env() -> tuple[str, ...]:
    lg = os.environ.get("HIKE2VEC_LIVE_LEAGUES") or ""
    return tuple(x for x in lg.replace(",", " ").split() if x in LEAGUES) or LEAGUES


def teams_on_site(league: str) -> set[str]:
    if league == "nfl":
        return NFL_TEAMS
    try:
        return {str(t["id"]) for t in json.loads((ROOT / "docs" / league / "data" / "ratings.json").read_text())["teams"]}
    except Exception:
        return set()


def _get(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": "hike2vec-research/1.0"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)


def scoreboard(league: str = "nfl", now: dt.datetime | None = None) -> list[dict]:
    """This week's games plus anything dated yesterday or today (UTC): id, state (pre/in/post), kickoff."""
    now = now or dt.datetime.now(dt.timezone.utc)
    days = [f"{(now - dt.timedelta(days=k)):%Y%m%d}" for k in (1, 0)]   # ESPN's scoreboard takes one date at a time
    base = f"https://site.api.espn.com/apis/site/v2/sports/football/{SLUG[league]}/scoreboard"
    rated = teams_on_site(league)
    events: dict[str, dict] = {}
    urls = []
    for g in GROUPS[league]:
        q = f"groups={g}&limit=300" if g else ""
        urls += [f"{base}?{q}"] + [f"{base}?dates={d}{'&' + q if q else ''}" for d in days]
    for url in urls:
        try:
            d = _get(url)
        except Exception as e:
            print(f"  scoreboard {url}: {e}")
            continue
        for e in d.get("events", []):
            c = (e.get("competitions") or [{}])[0]
            teams = {str((x.get("team") or {}).get("id")) for x in c.get("competitors", [])}
            stype = (e.get("season") or {}).get("type")
            if stype not in (2, 3) or not teams <= rated:
                continue                                   # preseason, Pro Bowl, college games outside Division I
            st = (e.get("status") or {}).get("type") or {}
            try:
                kick = dt.datetime.fromisoformat(e["date"].replace("Z", "+00:00"))
            except Exception:
                kick = None
            events[str(e["id"])] = {"id": str(e["id"]), "state": st.get("state"), "completed": bool(st.get("completed")),
                                    "kickoff": kick, "name": e.get("shortName"), "league": league}
    return list(events.values())


def finals_on_site(league: str = "nfl") -> set[str]:
    f = ROOT / "docs" / league / "data" / "games.json"
    try:
        return {str(g["id"]) for g in json.loads(f.read_text())["results"]}
    except Exception:
        return set()


def new_finals(events: list[dict]) -> list[dict]:
    have: dict[str, set[str]] = {}
    out = []
    for e in events:
        lg = e.get("league", "nfl")
        if lg not in have:
            have[lg] = finals_on_site(lg)
        if e["completed"] and e["id"] not in have[lg]:
            out.append(e)
    return out


# A refresh shortly before kickoff, so the stored forecast sees the last injury news (NFL inactives come out 90
# minutes before kickoff). It runs when a game kicks off within PREGAME_MIN minutes, at least PREGAME_LEAD minutes
# away so the refresh can finish first, and its stored forecast was made more than PREGAME_STALE minutes before kickoff.
PREGAME_MIN, PREGAME_LEAD, PREGAME_STALE = 75, 15, 85


def made_times(league: str = "nfl") -> dict[str, dt.datetime | None]:
    """Upcoming game id -> when its stored forecast was made (None: no stored forecast), from the published
    games.json. A game that isn't there gets no pregame refresh, since a refresh wouldn't forecast it either."""
    f = ROOT / "docs" / league / "data" / "games.json"
    try:
        up = json.loads(f.read_text())["upcoming"]
    except Exception:
        return {}
    out: dict[str, dt.datetime | None] = {}
    for g in up:
        try:
            out[str(g["id"])] = dt.datetime.fromisoformat(str(g["made"]).replace("Z", "+00:00"))
        except Exception:
            out[str(g["id"])] = None
    return out


def pregame_due(events: list[dict], now: dt.datetime | None = None, made: dict | None = None) -> list[dict]:
    """Games about to kick off whose stored forecast is older than the last injury news (see PREGAME_MIN). ``made``:
    league -> {game id -> when its forecast was made}; read from the site's games.json when not given."""
    now = now or dt.datetime.now(dt.timezone.utc)
    made = {} if made is None else made
    out = []
    for e in events:
        k = e.get("kickoff")
        if e.get("state") != "pre" or not k:
            continue
        if not (now + dt.timedelta(minutes=PREGAME_LEAD) <= k <= now + dt.timedelta(minutes=PREGAME_MIN)):
            continue
        lg = e.get("league", "nfl")
        if lg not in made:
            made[lg] = made_times(lg)
        if e["id"] not in made[lg]:
            continue
        m = made[lg][e["id"]]
        if m is None or m < k - dt.timedelta(minutes=PREGAME_STALE):
            out.append(e)
    return out


def all_scoreboards(leagues=None) -> list[dict]:
    return [e for lg in (leagues or leagues_from_env()) for e in scoreboard(lg)]


def report(new: list[dict]) -> list[str]:
    """Print (and hand to GitHub Actions) the leagues that have new finals."""
    lgs = [lg for lg in LEAGUES if any(e.get("league", "nfl") == lg for e in new)]
    print("leagues: " + " ".join(lgs))
    out = os.environ.get("GITHUB_OUTPUT")
    if out:
        with open(out, "a") as f:
            f.write(f"leagues={' '.join(lgs)}\n")
    return lgs


def is_active(events: list[dict], within_min: float, now: dt.datetime | None = None) -> bool:
    now = now or dt.datetime.now(dt.timezone.utc)
    soon = now + dt.timedelta(minutes=within_min)
    return any(e["state"] == "in" or (e["state"] == "pre" and e["kickoff"] and now - dt.timedelta(minutes=30) <= e["kickoff"] <= soon)
               for e in events)


def check() -> bool:
    ev = all_scoreboards()
    new = new_finals(ev)
    print(f"{len(new)} new final(s)" + (": " + ", ".join(e["name"] or e["id"] for e in new) if new else ""))
    report(new)
    return bool(new)


def active(within_min: float = 120) -> bool:
    ev = all_scoreboards()
    a = is_active(ev, within_min)
    live = [e["name"] for e in ev if e["state"] == "in"]
    print(f"games in progress: {', '.join(live) or 'none'}; active within {within_min:g} min: {a}")
    return a


def watch(max_min: float = 45, lead_min: float = 120) -> bool:
    """Poll until a new final appears (True), or until nothing is in progress or kicking off within ``lead_min``
    minutes, or ``max_min`` minutes pass (False). ``lead_min`` matches the window the workflow uses to start its next
    run, so a run never ends early only to be restarted at once."""
    t0 = time.time()
    while True:
        ev = all_scoreboards()
        new = new_finals(ev)
        if new:
            print(f"new final(s): {', '.join(e['name'] or e['id'] for e in new)}")
            report(new)
            return True
        soon = pregame_due(ev)
        if soon:
            print(f"refresh before kickoff: {', '.join(e['name'] or e['id'] for e in soon)}")
            report(soon)
            return True
        elapsed = (time.time() - t0) / 60
        if not is_active(ev, lead_min):
            print(f"no games in progress or starting within {lead_min:g} min; stopping after {elapsed:.0f} min")
            report([])
            return False
        if elapsed + POLL_SECONDS / 60 > max_min:
            print(f"no new finals in {elapsed:.0f} min; games still going")
            report([])
            return False
        time.sleep(POLL_SECONDS)
