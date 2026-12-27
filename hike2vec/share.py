"""Link previews: page summaries and 1200x630 share images built from the day's data.

Crawlers (iMessage, Slack, X, Discord) read static <meta> tags and never run the app, so every publish rewrites them.
site.py puts the summary in the description and Open Graph tags. This module gathers the words and numbers for the
pictures they point to, and cards.py draws them: docs/<league>/share.png (the top five and their title odds),
docs/share.png (the best two in both leagues), and docs/<league>/team/<slug>/share.png for every team (its Power, every
game so far and to come, and a few more numbers). Each picture says when its data was updated. The page's image URL ends
in ?v= and a hash of the image's bytes, so the URL changes exactly when the picture does, and apps that cache previews
by image URL fetch the new one.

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
from functools import lru_cache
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
    return cards.league(_wordmark(), _logo, name=NAMES[league], at=f"Updated {S['at']}", mid="Title" if odds else "",
                        top=[{**t, "mid": cards.percent(t.get("p_champ") or 0)} for t in S["top"]])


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
    rec = "–".join(str(x) for x in (t.get("w", 0), t.get("l", 0), *([t["t"]] if t.get("t") else [])))
    city = (t.get("name") or "").replace(t["team"], "").strip() if league == "nfl" else ""
    where = [city, f"No. {t['rank_cfp']}" if t.get("rank_cfp") else "", rec, t.get("div")]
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


def render_teams(league: str) -> dict[str, str]:
    """docs/<league>/team/<slug>/share.png for every team. Returns each slug's image version."""
    r = _load(league, "ratings.json") or {}
    teams = [t for t in r.get("teams") or [] if t.get("slug") and t.get("team")]
    if not teams:
        return {}
    fetch_logos(t.get("logo") for t in teams)
    ctx = {"at": et_time(r.get("updated")), "n": len(teams), "teams": {t["team"]: t for t in r["teams"]}, "week": r.get("wk_now"),
           "off_rank": _ranks(league, teams, "off", True), "def_rank": _ranks(league, teams, "def", False)}
    # Drawing stays on this thread (fonts aren't safe to share across threads). Compressing, which takes most of the
    # time, runs on the other cores while the next picture is drawn.
    from concurrent.futures import ThreadPoolExecutor
    jobs = {}
    with ThreadPoolExecutor(max(1, (os.cpu_count() or 2) - 1)) as ex:
        for t in teams:
            try:
                jobs[t["slug"]] = ex.submit(_encode, team_card(league, t, ctx))
            except Exception as e:  # one odd team shouldn't cost the rest their pictures
                print(f"  team picture {league}/{t['slug']}: {e!r}")
    out = {}
    for slug, job in jobs.items():
        try:
            out[slug] = _write(job.result(), SITE_ROOT / league / "team" / slug / "share.png")
        except Exception as e:
            print(f"  team picture {league}/{slug}: {e!r}")
    return out


def build() -> dict:
    """Summaries for every page, and their share images. Never raises (link previews must not break a publish)."""
    from .site import LEAGUES
    S = build_summaries()
    try:
        fetch_logos(t.get("logo") for lg in LEAGUES for t in S[lg].get("top", []))
        for lg in LEAGUES:
            if S[lg].get("top"):
                S[lg]["v"] = _save(league_card(lg, S[lg]), SITE_ROOT / lg / "share.png")
        S["home"]["v"] = _save(home_card(S), SITE_ROOT / "share.png")
    except Exception as e:  # missing Pillow or fonts: keep the text metadata, skip the images
        print(f"  share images skipped: {e!r}")
    return S
