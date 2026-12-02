"""Link previews: page summaries and 1200x630 share images built from the day's data.

Crawlers (iMessage, Slack, X, Discord) read static <meta> tags and never run the app, so every publish rewrites
them: site.py puts the summary in the description and Open Graph tags, and this module draws
docs/<league>/share.png (league, date, the headline, the top five) and docs/share.png. Fonts are bundled
(hike2vec/fonts: Inter, and JetBrains Mono for the logo; SIL OFL) so local runs and CI draw the same image.

The site's address comes from HIKE2VEC_SITE_URL (default: https://hike2vec.com, the custom domain in docs/CNAME).
"""
from __future__ import annotations

import datetime as dt
import json
import os
from pathlib import Path

from zoneinfo import ZoneInfo

from .config import SITE_ROOT

SITE_URL = os.environ.get("HIKE2VEC_SITE_URL", "https://hike2vec.com").rstrip("/")
W, H = 1200, 630
FONTS = Path(__file__).resolve().parent / "fonts"
C = {"bg": "#f6f6f4", "surface": "#fcfcfb", "line": "#e3e2de", "text": "#111111", "text2": "#52514e",
     "text3": "#8e8d86", "accent": "#2a78d6"}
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


def _pct(p: float) -> str:
    return "<1%" if p < 0.005 else f"{round(100 * p)}%"


def summary(league: str) -> dict:
    r = _load(league, "ratings.json")
    out = {"league": league, "top": [], "headline": None, "updated": None, "stamp": None}
    base = ("NFL power ratings, game forecasts, quarterback and player values, team styles, and playoff odds, "
            "updated as games finish." if league == "nfl" else
            "College football power ratings for every FBS and FCS team, game forecasts, quarterback and player values, "
            "team styles, and College Football Playoff odds, updated as games finish.")
    if not r or not r.get("teams"):
        out["desc"] = base
        return out
    d = et_date(r["updated"])
    out["updated"] = f"{d:%b} {d.day}, {d.year}"
    out["stamp"] = f"{d:%Y%m%d}"
    out["iso"] = _iso(r["updated"])
    out["label"] = r.get("label")
    out["top"] = [{"rank": t["rank"], "team": t["team"], "power": t.get("power"), "logo": t.get("logo")}
                  for t in sorted(r["teams"], key=lambda t: t["rank"])[:5]]
    no1 = out["top"][0]["team"]
    fav = max(r["teams"], key=lambda t: t.get("p_champ") or 0)
    ttl = TITLE.get(league, "title")
    if fav.get("p_champ"):
        out["headline"] = f"{ttl[0].upper() + ttl[1:]} favorite: {fav['team']}, {_pct(fav['p_champ'])}"
        fact = (f"No. 1 today and the {ttl} favorite: {no1} ({_pct(fav['p_champ'])})." if fav["team"] == no1
                else f"No. 1 today: {no1}. {ttl[0].upper() + ttl[1:]} favorite: {fav['team']} ({_pct(fav['p_champ'])}).")
    else:
        out["headline"] = f"No. 1 today: {no1}"
        fact = f"No. 1 today: {no1}."
    out["desc"] = f"{base} {fact}"
    return out


def build_summaries() -> dict:
    from .site import LEAGUES
    s = {lg: summary(lg) for lg in LEAGUES}
    first = next(iter(s.values()))
    s["home"] = {"desc": "Football power ratings, game forecasts, quarterback values, and playoff odds, updated as games "
                         "finish. Free, no ads.", "stamp": first.get("stamp"), "iso": first.get("iso"),
                 "updated": first.get("updated")}
    return s


# ------------------------------------------------------------------ drawing
def _font(weight: str, size: int):
    from PIL import ImageFont
    try:
        return ImageFont.truetype(str(FONTS / f"Inter-{weight}.otf"), size)
    except OSError:
        return ImageFont.load_default(size)


def _card(S: dict, title: str, sub: str, path: Path):
    from PIL import Image, ImageDraw
    from .brand import draw_logo
    img = Image.new("RGBA", (W, H), C["bg"])
    d = ImageDraw.Draw(img)
    x0 = 72
    draw_logo(img, x0, 62, 48, ink=C["text"], cut=C["bg"])
    d.text((x0, 170), title, font=_font("ExtraBold", 64), fill=C["text"])
    d.text((x0, 252), sub, font=_font("Medium", 30), fill=C["text2"])
    if S.get("headline"):
        d.text((x0, 312), S["headline"], font=_font("SemiBold", 30), fill=C["accent"])
    if S.get("top"):
        y = 380
        d.text((x0, y), "TOP 5 TODAY", font=_font("SemiBold", 22), fill=C["text3"])
        y += 36
        for t in S["top"]:
            d.text((x0, y), f"{t['rank']}. {t['team']}", font=_font("SemiBold", 28), fill=C["text"])
            if t.get("power") is not None:
                d.text((x0 + 420, y), f"{t['power']:+.1f}", font=_font("Medium", 28), fill=C["text2"])
            y += 38
    img.convert("RGB").save(path, optimize=True)


def build() -> dict:
    from .site import LEAGUES
    S = build_summaries()
    try:
        for lg in LEAGUES:
            s = S[lg]
            sub = " · ".join(x for x in (s.get("label"), s.get("updated")) if x)
            _card(s, f"{NAMES[lg]} power ratings", sub or "Ratings and forecasts", SITE_ROOT / lg / "share.png")
        first = S[next(iter(LEAGUES))]
        _card(first, "Football ratings and forecasts", "NFL and college football ratings, forecasts, and playoff odds",
              SITE_ROOT / "share.png")
    except Exception as e:  # images are optional
        print(f"  share images: {e}")
    return S
