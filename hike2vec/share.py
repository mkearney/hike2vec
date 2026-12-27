"""Link previews: page summaries and 1200x630 share images built from the day's data.

Crawlers (iMessage, Slack, X, Discord) read static <meta> tags and never run the app, so every publish rewrites them.
site.py puts the summary in the description and Open Graph tags. This module gathers the words and numbers for the
pictures they point to, and cards.py draws them. Each is called share.png and sits in its page's folder: home (the best
two in both leagues), a league (the top five and their title odds), its Games, Players, Prospects, and Playoffs pages (the
next games, or the top five), every team (its Power, every game so far and to come, and a few more numbers), the latest
games, and the best players. Each picture says when its data was updated. The page's image URL ends in ?v= and a hash of
the image's bytes, so the URL changes exactly when the picture does, and apps that cache previews by image URL fetch the
new one.

Team logos are downloaded once into data/logos (the Pages workflow keeps that folder in its cache). A team whose logo
can't be fetched gets its initials instead.

The site's address comes from HIKE2VEC_SITE_URL (default: https://hike2vec.com, the custom domain in docs/CNAME).
"""
from __future__ import annotations

import datetime as dt
import hashlib
import io
import json
import os
from functools import lru_cache, partial
from pathlib import Path

from zoneinfo import ZoneInfo

from . import cards
from .config import ROOT, SITE_ROOT

SITE_URL = os.environ.get("HIKE2VEC_SITE_URL", "https://hike2vec.com").rstrip("/")
NAMES = {"nfl": "NFL", "cfb": "College football"}
TITLE = {"nfl": "Super Bowl", "cfb": "national title"}


def _load(league: str, name: str):
    try:
        return json.loads((SITE_ROOT / league / "data" / name).read_text())
    except Exception:
        return None


ET = ZoneInfo("America/Detroit")


def _utc(updated) -> dt.datetime | None:
    """'2026-12-02 01:10 UTC' (how the data stores update times) -> an aware datetime."""
    try:
        return dt.datetime.strptime(str(updated).replace(" UTC", ""), "%Y-%m-%d %H:%M").replace(tzinfo=dt.timezone.utc)
    except (TypeError, ValueError):
        return None


def et_time(updated) -> str:
    """'2026-12-02 01:10 UTC' -> 'Dec 1, 8:10 PM ET'. The sites show times in Eastern time (Detroit)."""
    t = _utc(updated)
    if t is None:
        return str(updated or "")
    t = t.astimezone(ET)
    return f"{t:%b} {t.day}, {t.hour % 12 or 12}:{t:%M} {'AM' if t.hour < 12 else 'PM'} ET"


def et_date(updated) -> dt.date | None:
    """The Eastern-time calendar date of an update time."""
    t = _utc(updated)
    if t is not None:
        return t.astimezone(ET).date()
    try:
        return dt.date.fromisoformat(str(updated)[:10])
    except ValueError:
        return None


def _iso(updated):
    try:
        return dt.datetime.strptime(str(updated).replace(" UTC", ""), "%Y-%m-%d %H:%M").strftime("%Y-%m-%dT%H:%M:00Z")
    except ValueError:
        return None


def summary(league: str) -> dict:
    r = _load(league, "ratings.json")
    out = {"league": league, "top": [], "headline": None, "updated": None}
    base = ("NFL power ratings, game forecasts, quarterback and player values, team styles, and playoff odds, "
            "updated as games finish." if league == "nfl" else
            "College football power ratings for every FBS and FCS team, game forecasts, quarterback and player values, "
            "team styles, and College Football Playoff odds, updated as games finish.")
    if not r or not r.get("teams"):
        out["desc"] = base
        return out
    d = et_date(r["updated"])
    out["updated"] = f"{d:%b} {d.day}, {d.year}"
    out["iso"] = _iso(r["updated"])
    out["at"] = et_time(r["updated"])
    out["top"] = [{k: t.get(k) for k in ("rank", "team", "power", "logo", "color", "alt_color", "abbr", "p_champ")}
                  for t in sorted(r["teams"], key=lambda t: t["rank"])[:5]]
    no1 = out["top"][0]["team"]
    fav = max(r["teams"], key=lambda t: t.get("p_champ") or 0)
    ttl = TITLE.get(league, "title")
    if fav.get("p_champ"):
        out["headline"] = f"{ttl[0].upper() + ttl[1:]} favorite: {fav['team']}, {cards.percent(fav['p_champ'])}"
        fact = (f"No. 1 today and the {ttl} favorite: {no1} ({cards.percent(fav['p_champ'])})." if fav["team"] == no1
                else f"No. 1 today: {no1}. {ttl[0].upper() + ttl[1:]} favorite: {fav['team']} ({cards.percent(fav['p_champ'])}).")
    else:
        out["headline"] = f"No. 1 today: {no1}"
        fact = f"No. 1 today: {no1}."
    out["desc"] = f"{base} {fact}"
    return out


def build_summaries() -> dict:
    from .site import LEAGUES
    s = {lg: summary(lg) for lg in LEAGUES}
    first = max(s.values(), key=lambda x: x.get("iso") or "")    # the league updated most recently
    s["home"] = {"desc": "Football power ratings, game forecasts, quarterback values, and playoff odds, updated as games "
                         "finish. Free, no ads.", "iso": first.get("iso"), "at": first.get("at")}
    return s


# ------------------------------------------------------------------ pictures
# cards.py draws them. This is what it needs from the site: the logos, the words, and the numbers.
LOGO_H = 45                                     # how tall the brackets of the site's logo are
LOGO_CACHE = ROOT / "data" / "logos"


def _logo_file(url: str) -> Path:
    return LOGO_CACHE / (hashlib.sha1(url.encode()).hexdigest()[:16] + ".png")


def fetch_logos(urls) -> None:
    """Download any team logos missing from the cache, several at a time. Failures are skipped: the picture has the
    team's initials instead."""
    from concurrent.futures import ThreadPoolExecutor
    need = sorted({u for u in urls if u and not _logo_file(u).exists()})
    if not need:
        return
    LOGO_CACHE.mkdir(parents=True, exist_ok=True)

    def one(u):                                 # the standard library, since the Pages job installs only Pillow
        import urllib.request
        from .config import USER_AGENT
        for _ in range(2):
            try:
                with urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": USER_AGENT}),
                                            timeout=20) as r:
                    _logo_file(u).write_bytes(r.read())
                return
            except Exception:
                pass
    with ThreadPoolExecutor(12) as ex:
        list(ex.map(one, need))


@lru_cache(maxsize=2048)
def _logo(url: str | None, size: int):
    """A team logo scaled to fit a size x size box, from the on-disk cache (fetched if missing); None if unavailable."""
    if not url:
        return None
    from PIL import Image
    try:
        fetch_logos([url])
        im = Image.open(io.BytesIO(_logo_file(url).read_bytes())).convert("RGBA")
        box = im.getbbox()                     # trim transparent margins so every logo fills its box the same way
        if box:
            im = im.crop(box)
        im.thumbnail((size, size), Image.LANCZOS)
        return im
    except Exception:
        return None


@lru_cache(maxsize=1)
def _wordmark():
    """The site's logo, for the top of every picture."""
    from PIL import Image
    from .brand import LOGO_W, MARK_EM, draw_logo
    layer = Image.new("RGBA", (round(LOGO_H * LOGO_W / MARK_EM) + 8, LOGO_H + 8), (0, 0, 0, 0))
    draw_logo(layer, 0, 0, LOGO_H)
    return layer


def _encode(img) -> bytes:
    """The picture as PNG bytes. 256 colors, no dithering: it looks the same here and the file is about a third the
    size. The logo's ball is small but has a lot of shades, so six more copies of it sit below the picture while the colors are
    picked. Without them it comes out blotchy."""
    from PIL import Image
    w, h = img.size
    tall = Image.new("RGB", (w, h + LOGO_H), "#ffffff")
    tall.paste(img.convert("RGB"), (0, 0))
    x, y = cards.LOGO
    ball = tall.crop((x + LOGO_H // 4, y, x + LOGO_H // 4 + LOGO_H, y + LOGO_H))   # between the brackets
    for i in range(6):
        tall.paste(ball, (i * LOGO_H, h))
    buf = io.BytesIO()
    tall.quantize(256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE).crop((0, 0, w, h)).save(
        buf, "PNG", compress_level=9)
    return buf.getvalue()


def _write(data: bytes, path: Path) -> str:
    """Write a picture and return a short hash of its bytes (the version in the page's image URL)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return hashlib.sha1(data).hexdigest()[:10]


def _save(img, path: Path) -> str:
    return _write(_encode(img), path)


def version(path: Path) -> str | None:
    """The short hash of an image on disk, or None if it isn't there."""
    try:
        return hashlib.sha1(path.read_bytes()).hexdigest()[:10]
    except OSError:
        return None


def league_card(league: str, S: dict):
    odds = any(t.get("p_champ") for t in S["top"])
    return cards.ranking(_wordmark(), _logo, title=f"{NAMES[league]} top 5", at=f"Updated {S['at']}", word="Power", mid="Title" if odds else "",
                         top=[{"t": t, "last": cards.signed(t.get("power")), "mid": cards.percent(t.get("p_champ") or 0)} for t in S["top"]])


def home_card(S: dict):
    return cards.home(_wordmark(), _logo, title="Football ratings and forecasts", at=f"Updated {S['home']['at']}",
                      leagues=[(name, S[lg]["top"][:2]) for lg, name in (("nfl", "NFL"), ("cfb", "College")) if S[lg].get("top")])


def season(league: str, t: dict, teams: dict) -> list[dict]:
    """A team's games for its picture: who against, whether it's over, and the margin, or the one we expect."""
    out = []
    for g in (_load(league, f"teams/{t['slug']}.json") or {}).get("schedule") or []:
        home, done = g["home"] == t["team"], g.get("home_pts") is not None
        v = g["home_pts"] - g["away_pts"] if done else g.get("margin")
        opp = g["away" if home else "home"]
        out.append({"t": teams.get(opp), "name": opp, "done": done, "v": v if home or v is None else -v})
    return out


def team_card(league: str, t: dict, ctx: dict):
    """A team's picture, with the words, numbers, and season at the top of its page."""
    city = (t.get("name") or "").replace(t["team"], "").strip() if league == "nfl" else ""
    where = [city, f"No. {t['rank_cfp']}" if t.get("rank_cfp") else "", record(t), t.get("div")]
    stats = [("Offense", cards.tenth(t.get("off")), ctx["off_rank"].get(t["slug"], "")), ("Defense", cards.tenth(t.get("def")), ctx["def_rank"].get(t["slug"], ""))]
    # a team that can still win it all has its odds: of making the playoffs, or of the last game once the field is set
    p, cfb = t.get("p_playoffs"), league == "cfb"
    if p or (p is not None and not cfb):
        over = p == 1 if cfb else (ctx["week"] or 0) > 18
        stats += [("Final" if cfb else "Super Bowl", cards.percent(t.get("p_sb") or 0), "") if over else
                  ("Playoffs", cards.percent(p), f"{t['proj_w']:.1f} wins" if t.get("proj_w") is not None else ""),
                  ("Title", cards.percent(t.get("p_champ") or 0), "")]
    return cards.team(_wordmark(), _logo, t, name=t["team"], sub=", ".join(x for x in where if x), what=NAMES[league],
                      at=f"Updated {ctx['at']}", cap=f"Power, {cards.ordinal(t['rank'])} of {ctx['n']}", stats=stats,
                      games=season(league, t, ctx["teams"]))


def _ranks(league: str, teams: list, key: str, high_first: bool) -> dict:
    """Each slug's rank, counted the way the team's own page does: one more than how many teams are better, and in college
    among the teams at its level (FBS or FCS)."""
    have = [t for t in teams if t.get(key) is not None and t.get("slug")]
    peers = {t["slug"]: [x[key] for x in have if league != "cfb" or x.get("conf") == t.get("conf")] for t in have}
    return {t["slug"]: cards.ordinal(1 + sum(v > t[key] if high_first else v < t[key] for v in peers[t["slug"]])) for t in have}


def draw_all(folder: Path, cards_: dict) -> dict[str, str]:
    """Draws folder/<name>/share.png for each name: a function that returns its picture. Returns each one's version.
    Drawing stays on this thread (fonts aren't safe to share across threads). Compressing, which takes most of the time,
    runs on the other cores while the next picture is drawn."""
    from concurrent.futures import ThreadPoolExecutor
    jobs, out = {}, {}
    with ThreadPoolExecutor(max(1, (os.cpu_count() or 2) - 1)) as ex:
        for name, draw in cards_.items():
            try:
                jobs[name] = ex.submit(_encode, draw())
            except Exception as e:  # one odd team shouldn't cost the rest their pictures
                print(f"  picture {folder.name}/{name}: {e!r}")
    for name, job in jobs.items():
        try:
            out[name] = _write(job.result(), folder / name / "share.png")
        except Exception as e:
            print(f"  picture {folder.name}/{name}: {e!r}")
    return out


def render_teams(league: str) -> dict[str, str]:
    """docs/<league>/team/<slug>/share.png for every team. Returns each slug's image version."""
    r = _load(league, "ratings.json") or {}
    teams = [t for t in r.get("teams") or [] if t.get("slug") and t.get("team")]
    if not teams:
        return {}
    fetch_logos(t.get("logo") for t in teams)
    ctx = {"at": et_time(r.get("updated")), "n": len(teams), "teams": {t["team"]: t for t in r["teams"]}, "week": r.get("wk_now"),
           "off_rank": _ranks(league, teams, "off", True), "def_rank": _ranks(league, teams, "def", False)}
    return draw_all(SITE_ROOT / league / "team", {t["slug"]: partial(team_card, league, t, ctx) for t in teams})


# ------------------------------------------------------------------ what this site's data calls things
def record(t: dict) -> str:
    return "–".join(str(x) for x in (t.get("w", 0), t.get("l", 0), *([t["t"]] if t.get("t") else [])))


def games(league: str) -> tuple[list[dict], list[dict]]:
    """The games to come and the ones that are over: {"id", "start", "a": the visitors, "b": the home team, "neutral",
    "margin": how much we have the home team winning by, "p": its chance, "score": both teams', or nothing yet}."""
    def one(g: dict) -> dict:
        pts = [g.get("away_pts"), g.get("home_pts")]
        return {"id": str(g.get("id") or ""), "start": g.get("date"), "neutral": bool(g.get("neutral")), "a": g["away"], "b": g["home"],
                "margin": g.get("margin"), "p": g.get("p_home"), "score": None if None in pts else pts}
    d = _load(league, "games.json") or {}
    return [one(g) for g in d.get("upcoming") or []], [one(g) for g in d.get("results") or []]


# Each position group as the player pages have it (TABS in stats.js): what its players are called, the positions, the plays
# it takes to be ranked, the main number, the plain ones, and how many players get a picture in the NFL and in college.
GROUPS = [
    ("quarterback", "quarterbacks", ("QB",), ("db_n", 40), "db_imp", ("pass_yds", "pass_td", "pass_int", "db_val"), (40, 40)),
    ("running back", "running backs", ("RB", "FB"), ("rush_n", 25), "rush_imp", ("rush_yds", "rush_td", "rec_yds", "rush_val"), (45, 30)),
    ("receiver", "receivers", ("WR",), ("tgt_n", 15), "tgt_imp", ("rec_yds", "rec_td", "rec", "tgt_val"), (60, 40)),
    ("tight end", "tight ends", ("TE",), ("tgt_n", 15), "tgt_imp", ("rec_yds", "rec_td", "rec", "tgt_val"), (25, 10)),
    ("defensive lineman", "defensive linemen", ("DE", "DT", "NT", "DL", "EDGE"), ("def_g", 3), "def_imp", ("sacks", "tackles", "tfl", "def_val"), (40, 20)),
    ("linebacker", "linebackers", ("LB", "OLB", "ILB", "MLB", "DEF"), ("def_g", 3), "def_imp", ("tackles", "sacks", "tfl", "def_val"), (30, 15)),
    ("defensive back", "defensive backs", ("CB", "S", "SS", "FS", "DB", "SAF", "NB"), ("def_g", 3), "def_imp", ("pd", "ints", "tackles", "def_val"), (40, 20)),
]
WORDS = {"pass_yds": "Passing yards", "pass_td": "Touchdowns", "pass_int": "Interceptions", "rush_yds": "Rushing yards", "rush_td": "Touchdowns", "rec_yds": "Receiving yards", "rec_td": "Touchdowns",
         "rec": "Catches", "sacks": "Sacks", "tackles": "Tackles", "tfl": "Tackles for loss", "pd": "Passes defended", "ints": "Interceptions", "wpa": "WPA"}


def _number(k: str, v: float) -> str:
    if k == "wpa" or k.endswith("_val"):
        return cards.signed(v, 2 if k in ("wpa", "def_val") else 3)
    return f"{v:,.1f}" if k == "sacks" and v % 1 else f"{v:,.0f}"


def best_players(league: str) -> list[dict]:
    """The best players at each position by Impact, with the numbers at the top of their pages. Ranks are among everyone
    with enough plays there, and in college only the FBS."""
    cfb = league == "cfb"
    fbs = {t["team"] for t in (_load(league, "ratings.json") or {}).get("teams") or [] if not cfb or t.get("conf") == "FBS"}
    every = [p for p in (_load(league, "players.json") or {}).get("players") or [] if p.get("team") in fbs]
    out = []
    for job, noun, pos, (cut, least), main, plain, most in GROUPS:
        pool = [p for p in every if p.get("pos") in pos and (p.get(cut) or 0) >= least]
        # The data leaves out a count of nothing (no sacks), and a rate for a player who never had the play
        val = lambda p, k: p.get(k) if k == "wpa" or k.endswith(("_imp", "_val")) else p.get(k) or 0  # noqa: E731
        def place(p: dict, k: str) -> str:
            return "" if k == "pass_int" else cards.ordinal(1 + sum(x > val(p, k) for x in (val(q, k) for q in pool) if x is not None))
        ranked = sorted((p for p in pool if p.get(main) is not None), key=lambda p: -p[main])
        for p in ranked[:most[cfb]]:
            stats = [(WORDS.get(k, "Value"), _number(k, val(p, k)), place(p, k)) for k in (*plain, "wpa") if val(p, k) is not None]
            if len(stats) % 2:
                stats.append(("Games", str(p.get("g") or 0), ""))
            out.append({"id": str(p["id"]), "name": p["name"], "team": p["team"], "job": job, "sub": f"{p['team']}, {job}", "big": cards.signed(p[main], 2),
                        "impact": p[main], "cap": f"Impact, {place(p, main)} of {len(ranked):,}", "stats": stats})
    return out


def view_cards(league: str, S: dict) -> dict:
    """The pictures for a league's own pages: {view: (a function that draws it, what it shows)}. The rest use the league's."""
    r = _load(league, "ratings.json") or {}
    teams, at, out = {t["team"]: t for t in r.get("teams") or []}, f"Updated {S['at']}", {}
    top = partial(cards.ranking, _wordmark(), _logo, at=at)
    out["games"] = (partial(slate_card, league, S, teams), "the next games, with our spreads")
    qbs = [p for p in best_players(league) if p["job"] == "quarterback"][:5]            # the page opens on quarterbacks
    if qbs:
        out["players"] = (partial(top, title=f"{NAMES[league]} quarterbacks", word="Impact", mid="Yards", top=[
            _top_player(p, teams, p["big"], next(n for word, n, _ in p["stats"] if word == "Passing yards")) for p in qbs]), "the top five quarterbacks by Impact: " + ", ".join(p["name"] for p in qbs))
    fav = sorted((t for t in teams.values() if t.get("p_champ")), key=lambda t: -t["p_champ"])[:5]
    if fav:
        # once everyone left is in the playoffs, the chance of the last game says more
        final = all(t.get("p_playoffs") == 1 for t in fav)
        k, mid = ("p_sb", "Final" if league == "cfb" else "Super Bowl") if final else ("p_playoffs", "Playoffs")
        out["playoffs"] = (partial(top, title=f"{NAMES[league]} title odds", word="Title", mid=mid, top=[
            {"t": t, "last": cards.percent(t["p_champ"]), "mid": cards.percent(t.get(k) or 0)} for t in fav]), "the five title favorites: " + ", ".join(t["team"] for t in fav))
    d = _load(league, "prospects.json") or {}
    # the page's order: by the chance of the first round, among those who can enter this draft
    board = sorted((p for p in d.get("players") or [] if p.get("eligible") is not False), key=lambda p: -p["p32"])[:5]
    if board:
        out["prospects"] = (partial(top, title=f"{d['draft_year']} NFL draft", word="1st round", mid="Top 10", top=[
            _top_player(p, teams, cards.percent(p["p32"]), cards.percent(p["p10"])) for p in board]), "our top five prospects: " + ", ".join(p["name"] for p in board))
    return out


# ------------------------------------------------------------------ games
def _start(g: dict) -> dt.datetime | None:
    """When a game starts, in Eastern time."""
    try:
        return dt.datetime.fromisoformat(str(g["start"]).replace("Z", "+00:00")).astimezone(ET)
    except ValueError:
        return None


def et_day(g: dict) -> str:
    return f"{_start(g):%b} {_start(g).day}"


def _clock(t: dt.datetime) -> str:
    return f"{t.hour % 12 or 12}:{t:%M} {'AM' if t.hour < 12 else 'PM'}"


def slate_card(league: str, S: dict, teams: dict):
    """The Games page: the five best games of the next day that has any, by how high the two teams rank. A day with fewer
    than five takes in the days after it."""
    far = max((t["rank"] for t in teams.values()), default=0) + 1
    rank = lambda name: (teams.get(name) or {}).get("rank") or far  # noqa: E731
    days = {}
    for g in games(league)[0]:
        if g["margin"] is not None and _start(g):
            days.setdefault(_start(g).date(), []).append(g)
    picked, used = [], []
    for day in sorted(days):
        if len(picked) >= 5:
            break
        used.append(day)
        picked += sorted(days[day], key=lambda g: rank(g["a"]) + rank(g["b"]))[:5 - len(picked)]
    if not picked:
        return None
    one, rows = len(used) == 1, []
    for g in sorted(picked, key=_start):
        a, b, t = _team(teams, g["a"]), _team(teams, g["b"]), _start(g)
        best = b if g["margin"] > 0 else a
        rows.append({"when": _clock(t) if one else f"{t:%b} {t.day}", "a": a, "b": b, "at": "" if g["neutral"] else "@", "pick": best.get("abbr") or best["team"], "by": abs(g["margin"])})
    title = f"{NAMES[league]} games" + (f", {used[0]:%b} {used[0].day}" if one else "")
    return cards.slate(_wordmark(), _logo, title=title, at=f"Updated {S['at']}, times are Eastern" if one else f"Updated {S['at']}", games=rows)


def _team(teams: dict, name: str) -> dict:
    return teams.get(name) or {"team": name}


def recent_games(league: str) -> list[dict]:
    """The games that get a page of their own: the last three days' and the next day and a half's. People share a game while it's on
    or just after, and there are too many to draw them all."""
    now = dt.datetime.now(ET)
    ahead, done = games(league)
    return [g for g in done + ahead if g["id"] and _start(g) and now - dt.timedelta(days=3) < _start(g) < now + dt.timedelta(hours=36)]


def game_card(league: str, g: dict, teams: dict, at: str):
    t, done, sides = _start(g), g["score"] is not None, []
    for i, name in enumerate((g["a"], g["b"])):
        x = _team(teams, name)
        up = (g["score"][i] > g["score"][1 - i]) if done else g["margin"] is not None and (g["margin"] > 0) == bool(i) and abs(g["margin"]) >= 0.05
        n = f"{g['score'][i]:.0f}" if done else f"−{abs(g['margin']):.1f}" if up else ""
        sub = ", ".join(w for w in (cards.ordinal(x["rank"]) if x.get("rank") else "", record(x) if x.get("rank") else "") if w)
        sides.append({"t": x, "sub": sub, "p": None if g["p"] is None else g["p"] if i else 1 - g["p"], "n": n, "best": up})
    return cards.game(_wordmark(), _logo, what=f"{NAMES[league]}, {t:%b} {t.day}" + ("" if done else f", {_clock(t)} ET"), at=f"Updated {at}", sides=sides, done=done)


def render_games(league: str) -> list[tuple[dict, str | None]]:
    """docs/<league>/game/<id>/share.png for the latest games. Returns the games, each with its picture's version."""
    r, xs = _load(league, "ratings.json") or {}, recent_games(league)
    teams = {t["team"]: t for t in r.get("teams") or []}
    v = draw_all(SITE_ROOT / league / "game", {g["id"]: partial(game_card, league, g, teams, et_time(r.get("updated"))) for g in xs})
    return [(g, v.get(g["id"])) for g in xs]


# ------------------------------------------------------------------ players
def _top_player(p: dict, teams: dict, last: str, mid: str = "") -> dict:
    """A player's row in a list."""
    t = _team(teams, p["team"])
    return {"t": t, "name": p["name"], "note": t.get("abbr") or p["team"], "last": last, "mid": mid}


def render_players(league: str) -> list[tuple[dict, str | None]]:
    """docs/<league>/player/<team>/<id>/share.png for the best players. Returns the players, each with its picture's
    version and what the picture says."""
    r, xs = _load(league, "ratings.json") or {}, best_players(league)
    teams = {t["team"]: t for t in r.get("teams") or []}
    at = f"Updated {et_time(r.get('updated'))}"
    xs = [x for x in xs if (teams.get(x["team"]) or {}).get("slug")]
    v = draw_all(SITE_ROOT / league / "player", {f"{teams[x['team']]['slug']}/{x['id']}": partial(
        cards.player, _wordmark(), _logo, teams[x["team"]], name=x["name"], sub=x["sub"], what=NAMES[league], at=at, cap=x["cap"], big=x["big"], stats=x["stats"]) for x in xs})
    return [({**x, "slug": teams[x["team"]]["slug"]}, v.get(f"{teams[x['team']]['slug']}/{x['id']}")) for x in xs]


def build() -> dict:
    """Summaries for every page, and their share images. Never raises (link previews must not break a publish)."""
    from .site import LEAGUES
    S = build_summaries()
    try:
        fetch_logos(t.get("logo") for lg in LEAGUES for t in S[lg].get("top", []))
        for lg in LEAGUES:
            if S[lg].get("top"):
                S[lg]["v"] = _save(league_card(lg, S[lg]), SITE_ROOT / lg / "share.png")
                S[lg]["views"] = {}
                for view, (draw, says) in view_cards(lg, S[lg]).items():
                    img = draw()
                    if img is not None:
                        S[lg]["views"][view] = (_save(img, SITE_ROOT / lg / view / "share.png"), says)
        S["home"]["v"] = _save(home_card(S), SITE_ROOT / "share.png")
    except Exception as e:  # missing Pillow or fonts: keep the text metadata, skip the images
        print(f"  share images skipped: {e!r}")
    return S
