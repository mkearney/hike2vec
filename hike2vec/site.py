"""Static page shells: home (docs/index.html), a page for each view of each league, and one for each team.

Every page is the same small frame with its own title and link preview: the top bar, the menu, and an empty <main> that
docs/assets/app.js fills from the league's data (docs/<league>/data/). Search engines and readers without JavaScript get
a plain version of the page's main table there instead, with links to the other pages.

Each view of the app has its own address (/nfl/epa/, /nfl/team/chiefs/), and each fixed one gets a real page here. The
latest games and the best players get one too, so that a shared link shows a picture. The rest are too many to write out,
so docs/404.html is the app too, and GitHub Pages serves it for them.

Each publish rewrites these pages so link previews stay current: the day's summary goes into the description and
Open Graph / Twitter tags, next to a share image drawn from the same data (share.py). Team pages get their own.
Run ``python -m hike2vec site`` after changing this file (every publish does it too).
"""
from __future__ import annotations

import html
import json
import os
import re

from .config import SITE_ROOT

from . import brand, cards
from .share import et_time

MARK = brand.mark()          # ⟨football⟩, for the top bar (it also holds the page's copy of the ball)
LOGO = brand.logo()          # ⟨football⟩ hike2vec, for the Top 25 page
ICON = brand.favicon()
# Optional analytics snippet for the page head (e.g. Cloudflare Web Analytics), from HIKE2VEC_ANALYTICS.
ANALYTICS = os.environ.get("HIKE2VEC_ANALYTICS", "")


def asset_v(name: str) -> str:
    """Content hash for a shared asset, so browsers fetch the new file as soon as it changes (no stale CSS/JS)."""
    import hashlib
    f = SITE_ROOT / "assets" / name
    return hashlib.sha1(f.read_bytes()).hexdigest()[:10] if f.exists() else "0"


def import_map() -> str:
    """The front end is native ES modules (docs/assets/app.js and docs/assets/js/*.js, with no build step). The import
    map gives each module its content hash, the same way asset_v does for app.js, so a deploy that changes one module
    reaches readers at once. It has to come before any module script on the page, analytics included."""
    js = [f"js/{f.name}" for f in sorted((SITE_ROOT / "assets" / "js").glob("*.js"))]
    imports = {f"/assets/{f}": f"/assets/{f}?v={asset_v(f)}" for f in js}
    return f'<script type="importmap">{json.dumps({"imports": imports}, separators=(",", ":"))}</script>'


# the module a view's code is in, when it isn't named after the view
VIEW_FILE = {"ratings": "teams"}


def modules(*names: str) -> list[str]:
    """The addresses of these modules and of everything they import."""
    found: list[str] = []

    def add(name: str):
        f = SITE_ROOT / "assets" / name
        if name in found or not f.exists():
            return
        found.append(name)
        for m in re.findall(r'^import\s[^;]*?"\./(?:js/)?([\w-]+\.js)"', f.read_text(), re.M):
            add(f"js/{m}")

    for name in names:
        add(name)
    return [f"/assets/{name}?v={asset_v(name)}" for name in found]


def code(view: str | None = None) -> list[str]:
    """The modules a page needs to draw its first view: the app's own, and the view's. The rest load later (shell.js)."""
    return modules("app.js", *([f"js/{VIEW_FILE.get(view, view)}.js"] if view else []))


WIDE = "(width >= 900px) and (height >= 480px)"   # a computer (wide in shell.js)


def preload(urls: list[str], media: str = "") -> str:
    """Asks for modules all at once. Without this the browser finds them in rounds (app.js, then what it imports, then
    what those import), and each round waits on the network. ``media`` limits it to some screens."""
    return "".join(f'''\n  <link rel="modulepreload" href="{u}"{f' media="{media}"' if media else ""}>''' for u in urls)


def in_season() -> list[str]:
    """The leagues with games coming up, in the order home shows them."""
    from .share import _load
    return [lg for lg in HOME_ORDER if (_load(lg, "games.json") or {}).get("upcoming")]


def home_data() -> dict:
    """docs/home.json: the top five in every league, leagues with games coming up first."""
    from .share import _load
    on, keys = in_season(), ("rank", "team", "slug", "abbr", "logo", "color", "alt_color", "power", "w", "l", "t")
    tops = {lg: sorted((_load(lg, "ratings.json") or {}).get("teams") or [], key=lambda t: t["rank"])[:5] for lg in HOME_ORDER}
    return {"leagues": [{"league": lg, "top": [{k: t.get(k) for k in keys} for t in tops[lg]]}
                        for lg in sorted(HOME_ORDER, key=lambda lg: lg not in on) if tops[lg]]}


# ------------------------------------------------------------------ what a page does first
# The files each view waits for before it draws: the league's, or a whole address. A team's page also needs
# teams/<slug>.json, and a player's needs players/<team slug>.json.
TRACK = "https://raw.githubusercontent.com/mkearney/hoop2vec/bets/track.json"   # hoop2vec keeps both sites' record
EARLY = {"home": ["/home.json", "ratings.json", "games.json"], "ratings": ["ratings.json"], "team": ["ratings.json"], "players": ["ratings.json", "players.json"],
         "player": ["ratings.json", "players.json"], "games": ["ratings.json", "games.json"], "game": ["ratings.json", "games.json", "live_model.json"],
         "matchup": ["ratings.json", "model.json", "vectors.json", "games.json"], "prospects": ["ratings.json", "prospects.json"], "playoffs": ["ratings.json", "playoffs.json", "games.json"],
         "record": ["ratings.json", "games.json", TRACK], "styles": ["ratings.json", "style.json"], "epa": ["ratings.json"], "method": ["models.json", "backtest.json"], "top25": ["ratings.json"]}
# The first script on every page, ahead of the stylesheet. It puts on the reader's theme before anything is drawn, and
# asks for the page's data right away instead of after the modules load (data.js grab() takes the answers).
START_JS = '''
  <script>
    (() => {
      const root = document.documentElement;
      root.classList.add("js");
      try { const t = localStorage.getItem("hike2vec-theme"); if (t) root.dataset.theme ||= t; } catch (e) { /* storage blocked */ }%s
      window.EARLY = Object.fromEntries(files.map((f) => (/^(\\/|https:)/.test(f) ? f : `/${root.dataset.league}/data/${f}`)).map((u) => [u, fetch(u, { cache: "no-cache" }).catch(() => null)]));
    })();
  </script>'''
# Home and docs/404.html aren't built for one league, but the menu needs one. It's the one in the address (a
# player's page), or the one this reader last opened if it has games coming up, or the first one that does.
PICK_JS = '''
      const leagues = %s, on = %s, [at, view, arg] = location.pathname.split("/").filter(Boolean), inside = leagues.includes(at);
      let league = at;
      if (!inside) try { league = localStorage.getItem("league"); } catch (e) { /* storage blocked */ }
      root.dataset.league = inside || on.includes(league) ? league : on[0];
      const files = [...(%s[inside ? view : at || "home"] || [])];
      if (inside && arg && ["team", "player"].includes(view)) files.push(`${view}s/${arg}.json`);'''


def start(league: str | None, view: str, slug: str | None = None) -> str:
    if league:
        files = EARLY.get(view, []) + ([f"{view}s/{slug}.json"] if slug else [])
        # on a computer, Games also shows what each forecast is made of, and that takes the model
        more = f'\n      if (matchMedia("{WIDE}").matches) files.push("model.json", "vectors.json");' if view == "games" else ""
        return START_JS % f"\n      const files = {json.dumps(files)};{more}"
    files = {k: EARLY[k] for k in ("home", "team", "player", "game")}
    return START_JS % (PICK_JS % (json.dumps(list(LEAGUES)), json.dumps(in_season() or HOME_ORDER), json.dumps(files)))


ABOUT = {"nfl": "National Football League", "cfb": "NCAA Division I college football"}


def structured(*, title: str, desc: str, url: str, image: str | None, S: dict, league: str | None) -> dict:
    """schema.org graph: the site, this page (exact update time, image, what it's about) and, on a league page,
    today's top five as a ranked list of teams. The app rewrites the time and the list from the data it loads."""
    from .share import SITE_URL
    site_id = f"{SITE_URL}/#website"
    graph_extra: list[dict] = []
    page = {"@type": "WebPage", "@id": f"{url}#webpage", "url": url, "name": title, "description": desc,
            "inLanguage": "en", "isPartOf": {"@id": site_id}}
    if S.get("iso"):
        page["dateModified"] = S["iso"]
    if image:
        page["primaryImageOfPage"] = {"@type": "ImageObject", "url": image, "width": 1200, "height": 630}
    if league:
        page["about"] = {"@type": "SportsOrganization", "name": ABOUT[league]}
        data_url = f"{SITE_URL}/{league}/data/ratings.json"
        graph_extra.append({"@type": "Dataset", "@id": f"{url}#ratings", "name": f"hike2vec {ABOUT[league]} power ratings",
                            "description": f"Daily power ratings for every team in {'the ' if league == 'nfl' else ''}{ABOUT[league]}: "
                                           "power, adjusted offense and defense, EPA per play, the starting quarterback, strength of "
                                           "schedule and playoff odds.",
                            "url": url, "isAccessibleForFree": True, "creator": {"@id": site_id},
                            **({"dateModified": S["iso"]} if S.get("iso") else {}),
                            "distribution": [{"@type": "DataDownload", "encodingFormat": "application/json", "contentUrl": data_url}]})
        if S.get("top"):
            page["mainEntity"] = {"@type": "ItemList", "name": "Power ratings: top 5", "itemListOrder": "https://schema.org/ItemListOrderAscending",
                                  "numberOfItems": len(S["top"]), "itemListElement": [
                                      {"@type": "ListItem", "position": t["rank"], "item": {"@type": "SportsTeam", "name": t["team"]}}
                                      for t in S["top"]]}
    else:
        page["about"] = [{"@type": "SportsOrganization", "name": n} for n in ABOUT.values()]
    site = {"@type": "WebSite", "@id": site_id, "url": f"{SITE_URL}/", "name": "hike2vec",
            "description": "Free football analytics built from play-by-play data.", "inLanguage": "en"}
    return {"@context": "https://schema.org", "@graph": [site, page, *graph_extra]}


THEME_COLOR = ('\n  <meta name="theme-color" content="#ffffff" media="(prefers-color-scheme: light)">'
               '\n  <meta name="theme-color" content="#000000" media="(prefers-color-scheme: dark)">')
THEME_COLOR_LIGHT = '\n  <meta name="theme-color" content="#ffffff">'


def head(*, title: str, desc: str, path: str, img: str | None, stamp: str | None, img_alt: str, first: str, then: str,
         S: dict | None = None, league: str | None = None, light: bool = False, index: bool = True) -> str:
    """<head> with everything link previews and browsers read: description, canonical URL, Open Graph and Twitter
    card tags, icons, theme color and a small schema.org record. ``stamp`` versions the share image's URL: it's a
    hash of the image itself, so the URL changes whenever the picture does and apps that cache previews by image URL
    fetch the new one. ``first`` is the page's first script (start), and ``then`` asks for its code (preload).
    ``light`` keeps the page in the light theme whatever the reader's setting (the top 25). ``index=False``
    (docs/404.html) has no canonical URL and asks search engines to skip it."""
    from .share import SITE_URL
    def e(x: str) -> str:  # attributes are double-quoted: escape &, <, > and " (apostrophes stay readable)
        return html.escape(x, quote=False).replace('"', "&quot;")
    url = f"{SITE_URL}/{path}"
    image = f"{SITE_URL}/{img}" + (f"?v={stamp}" if stamp else "") if img else None
    ld = structured(title=title, desc=desc, url=url, image=image, S=S or {}, league=league)
    og_img = (f'''
  <meta property="og:image" content="{e(image)}">
  <meta property="og:image:type" content="image/png">
  <meta property="og:image:width" content="1200">
  <meta property="og:image:height" content="630">
  <meta property="og:image:alt" content="{e(img_alt)}">
  <meta name="twitter:image" content="{e(image)}">
  <meta name="twitter:image:alt" content="{e(img_alt)}">''' if image else "")
    return f'''<!doctype html>
<html lang="en" data-site="hike2vec"{f' data-league="{league}"' if league else ""}{' data-theme="light"' if light else ""}>
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
  <title>{e(title)}</title>
  <meta name="description" content="{e(desc)}">
  {f'<link rel="canonical" href="{e(url)}">' if index else ""}
  <meta name="robots" content="{"index, follow, max-image-preview:large" if index else "noindex"}">{first}{THEME_COLOR_LIGHT if light else THEME_COLOR}
  <link rel="preload" href="/assets/fonts/google-sans.woff2" as="font" type="font/woff2" crossorigin>
  <link rel="stylesheet" href="/assets/style.css?v={asset_v("style.css")}">
  {import_map()}{then}
  <meta property="og:type" content="website">
  <meta property="og:site_name" content="hike2vec">
  <meta property="og:locale" content="en_US">
  <meta property="og:title" content="{e(title)}">
  <meta property="og:description" content="{e(desc)}">
  <meta property="og:url" content="{e(url)}">{f"""
  <meta property="og:updated_time" content="{e(S["iso"])}">""" if (S or {}).get("iso") else ""}
  <meta name="twitter:card" content="{"summary_large_image" if image else "summary"}">
  <meta name="twitter:title" content="{e(title)}">
  <meta name="twitter:description" content="{e(desc)}">{og_img}
  <link rel="icon" href="{ICON}" type="image/svg+xml">
  <link rel="icon" href="/assets/icon-32.png?v={asset_v("icon-32.png")}" sizes="32x32" type="image/png">
  <link rel="apple-touch-icon" href="/assets/apple-touch-icon.png?v={asset_v("apple-touch-icon.png")}">
  <script type="application/ld+json" id="ld">{json.dumps(ld, ensure_ascii=False).replace("</", "<\\/")}</script>
  {ANALYTICS}
</head>
'''


LEAGUES = {
    "nfl": {"name": "NFL", "full": "the NFL",
            "blurb": "Ratings, quarterbacks, players, forecasts, and playoff odds."},
    "cfb": {"name": "College", "full": "Division I college football",
            "blurb": "Every FBS and FCS team: ratings, quarterbacks, players, forecasts, and College Football Playoff odds."},
}
PRO_LEAGUES = ("nfl",)
COLLEGE = ("cfb",)
HOME_ORDER = ["nfl", "cfb"]
AVG_TEAM = {"nfl": "an average NFL team", "cfb": "an average FBS team"}
MENU_NAMES = {"nfl": "NFL", "cfb": "College"}   # as in docs/assets/app.js
# The menu's links, and what's in the More menu. Each view's key is its route and its folder. Teams is the league's front
# page, /<league>/, and its key is ratings.
MENU = [("games", "Games"), ("ratings", "Teams"), ("players", "Players"), ("matchup", "Matchups")]
MORE = [("playoffs", "Playoffs"), ("prospects", "Prospects"), ("top25", "Top 25"), ("epa", "EPA per play"), ("record", "Track record"),
        ("styles", "Styles"), ("method", "Method")]


def address(league: str, view: str = "ratings") -> str:
    return f"/{league}/" if view == "ratings" else f"/{league}/{view}/"


# ------------------------------------------------------------------ the frame around every page
def _icon(box: int, width: float, d: str) -> str:
    return f'<svg class="ico" viewBox="0 0 {box} {box}" aria-hidden="true" stroke-width="{width}"><path d="{d}"/></svg>'


# On a page that isn't built for one league, this puts the one the first script picked in the top bar and the links.
LEAGUE_JS = '''
  <script>
    (() => {
      const lg = document.documentElement.dataset.league, name = %s[lg], button = document.querySelector(".league");
      button.setAttribute("aria-label", `League: ${name}`);
      button.firstElementChild.textContent = name;
      document.querySelectorAll("#nav a").forEach((a) => a.setAttribute("href", a.getAttribute("href").replace(/^\\/\\w+/, `/${lg}`)));
      const on = document.querySelector(`#nav [data-route="${{ team: "ratings", player: "players", game: "games" }[location.pathname.split("/")[2]]}"]`);
      if (on) on.classList.add("on");
    })();
  </script>'''
# The margins clear an iPhone's camera, and the ball starts on this page's section (bleed and roll in shell.js).
BALL_JS = '''
  <script>
    (() => {
      const root = document.documentElement, on = document.querySelector("#nav .on"), ball = document.querySelector("#nav .ball");
      root.classList.toggle("bleed", root.clientWidth >= Math.max(screen.width, screen.height));
      if (on) ball.style.cssText = `opacity: 1; transition: none; transform: translateX(${on.offsetLeft + on.offsetWidth / 2}px)`;
    })();
  </script>'''


def top_bar(league: str | None, view: str) -> str:
    """The top bar and the menu. They're part of the page, so they show before the app loads. shell.js makes them work."""
    lg = league or (in_season() or HOME_ORDER)[0]
    name = MENU_NAMES[lg]
    section = {"home": None, "team": "ratings", "playoffs": "ratings", "game": "games", "player": "players"}.get(view, view if view in dict(MENU) else "more")
    on = lambda k: ' class="on" aria-current="page"' if k == section else ""  # noqa: E731
    links = "".join(f'<a href="{address(lg, k)}" data-route="{k}"{on(k)}>{words}</a>' for k, words in MENU)
    return f'''<header class="top">
    <a class="skip" href="#app">Skip to content</a>
    <a class="home" href="/" aria-label="hike2vec home">{MARK}</a>
    <nav id="nav" class="nav" aria-label="Sections"><div>{links}<button data-route="more"{on("more")} aria-expanded="false">More</button>
      <span class="ball" aria-hidden="true">{brand.ball("dot")}</span></div></nav>
    <div class="tools"><button class="league" aria-expanded="false" aria-label="League: {name}"><span>{name}</span>{_icon(12, 2, "M2 4.2 6 8.2 10 4.2")}</button>
      <button class="icon search" aria-label="Search">{_icon(20, 1.8, "M14.5 8.6a5.9 5.9 0 1 1-11.8 0 5.9 5.9 0 0 1 11.8 0M13.2 13.2l4.3 4.3")}</button></div>
  </header>{"" if league else LEAGUE_JS % json.dumps(MENU_NAMES, ensure_ascii=False)}{BALL_JS}'''


def links(league: str | None) -> str:
    """Links to every page, for search engines and readers without JavaScript. Everyone else has the menus."""
    own = {"ratings", *views(league), *(["top25"] if league in COLLEGE else [])} if league else set()
    rows = ([(address(league, k), words) for k, words in MENU + MORE if k in own]
            + [(address(lg), name) for lg, name in MENU_NAMES.items() if lg != league]
            + [("https://hoop2vec.net/bets/", "Simulated bets"), ("https://github.com/mkearney/hike2vec", "GitHub")])
    return '<nav class="basic" aria-label="Pages">' + "".join(f'<a href="{u}">{words}</a>' for u, words in rows) + "</nav>"


def body(league: str | None, view: str, plain: str) -> str:
    """The app: the frame, and <main>, which holds the plain version of the page until the app draws the real one."""
    return f'''<body>
  {top_bar(league, view)}
  <main id="app">{plain}
    {links(league)}</main>
  <div id="tooltip" class="tooltip" role="tooltip"></div>
  {brand.templates()}
  <script type="module" src="/assets/app.js?v={asset_v("app.js")}" onerror="document.documentElement.classList.remove('js')"></script>
</body>
</html>
'''


# the fixed views that get their own page (docs/<league>/<view>/), and the words after the league in their titles
VIEW_TITLES = {"epa": "EPA per play", "players": "players", "playoffs": "playoff odds", "prospects": "NFL draft prospects", "matchup": "matchups",
               "games": "games and forecasts", "record": "forecast track record", "styles": "team styles", "method": "method"}
LEAGUE_TITLE = {"nfl": "NFL", "cfb": "College football"}


def views(league: str) -> list[str]:
    return [k for k in VIEW_TITLES if k != "prospects" or league in COLLEGE]


def _signed(v, d: int = 1) -> str:
    """+12.3, −4.0, or 0.0, and nothing when there's no number."""
    if v is None:
        return ""
    x = round(v, d)
    return f"{'+' if x > 0 else '−' if x < 0 else ''}{abs(x):.{d}f}"


def _record(t: dict, dash: str = "-") -> str:
    """12-4, or 12-4-1 with a tie."""
    return dash.join(str(x) for x in (t.get("w", 0), t.get("l", 0), *([t["t"]] if t.get("t") else [])))


def league_page(league: str, S: dict | None = None, view: str = "ratings") -> str:
    """The app at one of its fixed views: docs/<league>/index.html (teams) or docs/<league>/<view>/index.html."""
    from .share import summary, version
    S = S or summary(league)
    pro = league in PRO_LEAGUES
    if view == "ratings":
        name = f"{LEAGUE_TITLE[league]} power ratings, forecasts, and {'playoff' if pro else 'CFP'} odds"
        plain = crawl_summary(league, S)
    else:
        name = "College Football Playoff odds" if view == "playoffs" and not pro else f"{LEAGUE_TITLE[league]} {VIEW_TITLES[view]}"
        plain = f'<section class="basic"><h1>{name}</h1><noscript><p>This page needs JavaScript.</p></noscript></section>'
    v = S.get("v") or version(SITE_ROOT / league / "share.png")
    alt = (f"hike2vec {'NFL' if pro else 'college football'} power ratings" + (f", updated {S['updated']}" if S.get("updated") else "")
           + (f". {S['headline']}." if S.get("headline") else "")
           + (" Top 5: " + ", ".join(t["team"] for t in S["top"]) + "." if S.get("top") else ""))
    img = f"{league}/share.png"
    if view in (S.get("views") or {}):              # a page with a picture of its own
        (v, says), img = S["views"][view], f"{league}/{view}/share.png"
        alt = f"hike2vec {name}, {says}."
    then = preload(code(view))
    if view == "games":
        then += preload([u for u in code("matchup") if u not in code(view)], WIDE)
    return head(title=f"{name} · hike2vec", desc=S["desc"], path=address(league, view)[1:], img=img if v else None,
                stamp=v, img_alt=alt, first=start(league, view), then=then, S=S, league=league) + body(league, view, plain)


def fallback_page() -> str:
    """docs/404.html. GitHub Pages serves it for any path with no file, which is how player and game pages open (there
    are too many to write out). Anywhere outside the leagues' folders, it says there's no page (shell.js missing)."""
    base = code()
    extra = {v: [u for u in code(v) if u not in base] for v in ("player", "game")}
    then = preload(base) + f'''
  <script>
    for (const href of ({json.dumps(extra)})[location.pathname.split("/")[2]] || []) document.head.append(Object.assign(document.createElement("link"), {{ rel: "modulepreload", href }}));
  </script>'''
    return head(title="hike2vec", desc="Football Analytics.", path="", img=None, stamp=None, img_alt="",
                first=start(None, "home"), then=then, index=False) + body(None, "home", '''<section class="basic"><h1>No page here</h1>
    <noscript><p>Player and game pages need JavaScript.</p></noscript></section>''')


T25_NAME = {"cfb": "College football"}


def top25_page(league: str, S: dict | None = None) -> str:
    """docs/<league>/top25/ (hike2vec.com/cfb/top25/): today's top 25 on one screen, made for a phone screenshot.
    It's always in the light theme, with the logo, the league, and the date, and the rows stretch to fill the screen.
    js/top25.js gives the rows their logos and colors."""
    from .share import _load, summary, version
    S = S or summary(league)
    e, name = html.escape, T25_NAME[league]
    r = _load(league, "ratings.json") or {}
    top = sorted(r.get("teams") or [], key=lambda t: t["rank"])[:25]
    rows = "".join(f'<li><i>{t["rank"]}</i><a class="who" href="{address(league, "team/" + t["slug"])}"><span class="nm">{e(t["team"])}</span></a>'
                   f'<span>{_record(t, "–")}</span><span class="slab off">{_signed(t.get("power"))}</span></li>' for t in top)
    v = S.get("v") or version(SITE_ROOT / league / "share.png")
    desc = f"{name} top 25 by hike2vec power rating" + (f", {S['updated']}" if S.get("updated") else "") + "."
    alt = f"hike2vec {name[0].lower() + name[1:]} top 25" + (". Top 5: " + ", ".join(t["team"] for t in S["top"]) + "." if S.get("top") else "")
    return head(title=f"{name} top 25 · hike2vec", desc=desc, path=f"{league}/top25/", img=f"{league}/share.png" if v else None, stamp=v,
                img_alt=alt, first=start(league, "top25"), then=preload(modules("js/top25.js")), S=S, league=league, light=True) + f'''<body>
  <main class="t25" id="t25">
    <header><a class="home" href="{address(league)}" aria-label="{MENU_NAMES[league]} teams">{LOGO}</a><p><b>{name}</b><span>{S.get("updated") or ""}</span></p></header>
    <div class="t25-h"><h1>Top 25</h1><span>W-L</span><span>Power</span></div>
    <ol>{rows}</ol>
  </main>
  <script type="module" src="/assets/js/top25.js?v={asset_v("js/top25.js")}"></script>
</body>
</html>
'''


def crawl_summary(league: str, S: dict) -> str:
    """Today's full ratings table as plain HTML, for crawlers and AI agents that don't run JavaScript (most don't).
    The app replaces it, and the stylesheet hides it before then, so other readers never see it."""
    from .share import _load
    r = _load(league, "ratings.json")
    if not r or not r.get("teams"):
        return ""
    e = html.escape
    f = lambda v, d=1: "" if v is None else f"{v:.{d}f}"  # noqa: E731
    team = lambda t: f'<a href="{address(league, "team/" + t["slug"])}">{e(t["team"])}</a>' if t.get("slug") else e(t["team"])  # noqa: E731
    rows = "".join(
        f"<tr><td>{t['rank']}</td><td>{team(t)}</td><td>{e(t.get('div') or '')}</td><td>{_record(t) if t.get('w') is not None else ''}</td>"
        f"<td>{_signed(t.get('power'))}</td><td>{f(t.get('off'))}</td><td>{f(t.get('def'))}</td><td>{e(t.get('qb') or '')}</td><td>{_signed(t.get('sos'))}</td></tr>"
        for t in sorted(r["teams"], key=lambda t: t["rank"]))
    return f'''<section class="basic">
    <h1>{LEAGUE_TITLE[league]} power ratings</h1>
    <p>{e(S.get("desc", ""))}</p>
    <p>Updated {e(et_time(r.get("updated", "")))}. Power is how many points a team would beat {AVG_TEAM[league]} by on a neutral field (0 = average). Offense and defense are opponent-adjusted points scored and allowed per game. QB is the expected starter for the next game. SOS is the average Power of the opponents faced.</p>
    <table><thead><tr><th>Rank</th><th>Team</th><th>{"Division" if league in PRO_LEAGUES else "Conference"}</th><th>W-L</th><th>Power</th><th>Offense</th><th>Defense</th><th>QB</th><th>SOS</th></tr></thead>
    <tbody>{rows}</tbody></table>
    <p>Data: <a href="/{league}/data/ratings.json">ratings.json</a>. Method: <a href="/{league}/method/">how it works</a>.</p>
  </section>'''


def home_page(summaries: dict | None = None) -> str:
    """docs/index.html. Its plain version is the top five in every league."""
    from .share import build_summaries, version
    summaries, e = summaries or build_summaries(), html.escape

    def team(lg: str, t: dict) -> str:
        name = f'<a href="{address(lg, "team/" + t["slug"])}">{e(t["team"])}</a>' if t.get("slug") else e(t["team"])
        return f'<li>{name}{f", {_record(t, "–")}" if t.get("w") is not None else ""}, {_signed(t.get("power"))}</li>'
    fives = "".join(f'<h2><a href="{address(x["league"])}">{MENU_NAMES[x["league"]]}</a></h2><ol>{"".join(team(x["league"], t) for t in x["top"])}</ol>'
                    for x in home_data()["leagues"])
    H = summaries.get("home", {})
    alt = "hike2vec: football analytics for the NFL and college football" + "".join(
        f". {LEAGUES[lg]['name']} top 3: " + ", ".join(t["team"] for t in summaries[lg]["top"][:3])
        for lg in LEAGUES if summaries.get(lg, {}).get("top"))
    hv = H.get("v") or version(SITE_ROOT / "share.png")
    return head(title="hike2vec · Football Analytics", desc=H.get("desc", ""), path="", img="share.png" if hv else None,
                stamp=hv, img_alt=alt + ".", first=start(None, "home"), then=preload(code("home")), S=H) + body(None, "home", f'''<section class="basic">
    <h1>Football Analytics</h1>
    <p>The top five teams in each league by Power, which is points better than an average team.</p>
    {fives}</section>''')


def team_page(league: str, t: dict, updated: str | None = None, img_v: str | None = None) -> str:
    """The app's team page (docs/<league>/team/<slug>/), with the team's own title, description and share image, so a
    shared link shows the team's numbers. The team's line from today's ratings sits in plain HTML for search engines
    and readers without JavaScript; the app draws the full page over it."""
    e = html.escape
    pro = league in PRO_LEAGUES
    f = lambda v, d=1: "" if v is None else f"{v:.{d}f}"  # noqa: E731
    pct = lambda v: "" if v is None else f"{100 * v:.0f} percent"  # noqa: E731
    name, slug = t["team"], t["slug"]
    record = _record(t)
    where = "the NFL" if pro else "Division I"          # college ranks run across FBS and FCS together
    desc = (f"{t.get('name') or name} power rating: #{t['rank']} in {where}, {_signed(t.get('power'))} Power, {record}. "
            f"Offense, defense, EPA per play, quarterback, schedule, and playoff odds, updated as games finish.")
    title = f"{name} {'' if pro else 'football '}ratings and forecasts · hike2vec".replace("  ", " ")
    rows = [("Rank", f"#{t['rank']} in {where}"), ("Record", record),
            ("Conference" if not pro else "Division", t.get("div") or ""), ("Subdivision", "" if pro else t.get("conf") or ""),
            ("CFP ranking", f"#{t['rank_cfp']}" if t.get("rank_cfp") else ""), ("AP ranking", f"#{t['rank_ap']}" if t.get("rank_ap") else ""),
            ("Power", _signed(t.get("power"))), ("Adjusted points scored", f(t.get("off"))), ("Adjusted points allowed", f(t.get("def"))),
            ("Offense EPA per play", _signed(t.get("epa_o"), 3)), ("Defense EPA per play", _signed(t.get("epa_d"), 3)),
            ("Strength of schedule", _signed(t.get("sos"))), ("Expected starting QB", t.get("qb") or ""),
            ("Projected wins", f(t.get("proj_w"))), ("Playoff odds", pct(t.get("p_playoffs")))]
    tips = {"Power": f"Points better than {AVG_TEAM[league]} on a neutral field. 0 is average.",
            "Offense EPA per play": "Expected points added per play. Higher is better.",
            "Defense EPA per play": "Expected points added per play by opponents. Lower is better.",
            "Strength of schedule": "Average Power of the opponents faced."}
    table = "".join(f"<tr><th{f' title=\"{tips[k]}\"' if k in tips else ''}>{k}</th><td>{e(str(v))}</td></tr>"
                    for k, v in rows if v not in ("", None))
    from .share import _iso
    alt = (f"{t.get('name') or name}: #{t['rank']} in {where}, {_signed(t.get('power'))} Power, {record}"
           + (f", updated {et_time(updated)}" if updated else "") + ".")
    plain = f'''<section class="basic">
    <h1>{e(t.get('name') or name)}</h1>
    <table><tbody>{table}</tbody></table>
  </section>'''
    return head(title=title, desc=desc, path=f"{league}/team/{slug}/", img=f"{league}/team/{slug}/share.png" if img_v else None,
                stamp=img_v, img_alt=alt, first=start(league, "team", slug), then=preload(code("team")),
                S={"iso": _iso(updated)} if updated else {}, league=league) + body(league, "team", plain)


def write_team_pages() -> dict[str, list[str]]:
    """Writes docs/<league>/team/<slug>/index.html, and its share image, for every team in each league's ratings.
    Returns the slugs."""
    import shutil
    from .share import _load, render_teams
    out = {}
    for lg in LEAGUES:
        r = _load(lg, "ratings.json") or {}
        base = SITE_ROOT / lg / "team"
        shutil.rmtree(base, ignore_errors=True)
        try:
            versions = render_teams(lg)
        except Exception as e:  # images are optional: the pages still go out without them
            print(f"  team share images ({lg}) skipped: {e!r}")
            versions = {}
        out[lg] = []
        for t in r.get("teams") or []:
            if not t.get("slug") or not t.get("team"):
                continue
            d = base / t["slug"]
            d.mkdir(parents=True, exist_ok=True)
            (d / "index.html").write_text(team_page(lg, t, r.get("updated"), versions.get(t["slug"])))
            out[lg].append(t["slug"])
    return out


def game_page(league: str, g: dict, img_v: str | None) -> str:
    """The app's page for one of the latest games (docs/<league>/game/<id>/), with the forecast or the score in its preview.
    It's only here for a few days, so search engines skip it."""
    from .share import NAMES, et_day
    p, m = g["p"], g["margin"]
    said = None
    if p is not None and m is not None:
        best, chance = (g["b"], p) if m > 0 else (g["a"], 1 - p)
        said = f"{best} by {abs(m):.1f}, with a {cards.percent(chance).replace('%', ' percent')} chance to win"
    day, at = et_day(g), "vs." if g["neutral"] else "at"
    if g["score"]:
        name = f"{g['a']} {g['score'][0]:.0f}, {g['b']} {g['score'][1]:.0f}"
        desc = f"{NAMES[league]}, {day}." + (f" Before the game we had {said}." if said else "")
    else:
        name = f"{g['a']} {at} {g['b']}"
        desc = f"{NAMES[league]}, {day}." + (f" We have {said}." if said else "")
    plain = f'<section class="basic"><h1>{html.escape(name)}</h1><p>{html.escape(desc)}</p></section>'
    return head(title=f"{name} · hike2vec", desc=desc, path=f"{league}/game/{g['id']}/", img=f"{league}/game/{g['id']}/share.png" if img_v else None, stamp=img_v,
                img_alt=f"{name}. {desc}", first=start(league, "game"), then=preload(code("game")), league=league, index=False) + body(league, "game", plain)


def player_page(league: str, p: dict, img_v: str | None) -> str:
    """The app's page for one of the best players (docs/<league>/player/<team>/<id>/), with the player's numbers in its
    preview."""
    e, path = html.escape, f"{league}/player/{p['slug']}/{p['id']}/"
    desc = f"{p['sub']}. {p['cap']}: {p['big']}. " + ", ".join(f"{word} {number}" for word, number, _ in p["stats"]) + "."
    table = "".join(f"<tr><th>{e(word)}</th><td>{e(number)}{f' ({place})' if place else ''}</td></tr>" for word, number, place in [("Impact", p["big"], ""), *p["stats"]])
    plain = f'''<section class="basic">
    <h1>{e(p["name"])}</h1>
    <p>{e(p["sub"])}</p>
    <table><tbody>{table}</tbody></table>
  </section>'''
    return head(title=f"{p['name']}, {p['team']} · hike2vec", desc=desc, path=path, img=f"{path}share.png" if img_v else None, stamp=img_v, img_alt=f"{p['name']}, {desc}",
                first=start(league, "player", p["slug"]), then=preload(code("player")), league=league) + body(league, "player", plain)


def write_game_and_player_pages():
    """A page and a picture for the latest games and the best players in every league. docs/404.html still opens the rest,
    but it answers 404, and apps don't make a preview of that."""
    import shutil
    from .share import render_games, render_players
    for lg in LEAGUES:
        for kind, render, page, where in (("game", render_games, game_page, lambda g: g["id"]), ("player", render_players, player_page, lambda p: f"{p['slug']}/{p['id']}")):
            shutil.rmtree(SITE_ROOT / lg / kind, ignore_errors=True)
            try:
                for x, v in render(lg):
                    d = SITE_ROOT / lg / kind / where(x)
                    d.mkdir(parents=True, exist_ok=True)
                    (d / "index.html").write_text(page(lg, x, v))
            except Exception as e:  # these are extras: the app opens without them
                print(f"  {kind} pages ({lg}) skipped: {e!r}")


def write():
    from .share import build
    from . import logos
    logos.write()  # docs/logos: small copies of the team logos, before any page links to them
    summaries = build()
    (SITE_ROOT / "index.html").write_text(home_page(summaries))
    (SITE_ROOT / "home.json").write_text(json.dumps(home_data(), ensure_ascii=False))
    for lg in LEAGUES:
        d = SITE_ROOT / lg
        d.mkdir(parents=True, exist_ok=True)
        (d / "index.html").write_text(league_page(lg, summaries.get(lg)))
        for v in views(lg):
            (d / v).mkdir(exist_ok=True)
            (d / v / "index.html").write_text(league_page(lg, summaries.get(lg), v))
        if lg in COLLEGE:
            (d / "top25").mkdir(exist_ok=True)
            (d / "top25" / "index.html").write_text(top25_page(lg, summaries.get(lg)))
    (SITE_ROOT / "404.html").write_text(fallback_page())
    (SITE_ROOT / ".nojekyll").touch()
    a = SITE_ROOT / "assets"
    if not (a / "icon-512.png").exists():
        brand.icons(a)
    write_crawl_files(summaries, write_team_pages())
    write_game_and_player_pages()
    from . import model_cards
    model_cards.write_all()  # docs/<league>/data/models.json: the Method page's model cards
    copy_live_models()


def copy_live_models():
    """The live game page's models (expected points and in-game win probability, as plain trees) go from
    artifacts/<league>/live_model.json, where the retrain commits them, to docs/<league>/data/."""
    import shutil
    from .config import ROOT
    for lg in LEAGUES:
        src, dst = ROOT / "artifacts" / lg / "live_model.json", SITE_ROOT / lg / "data"
        if src.exists() and dst.is_dir():
            shutil.copyfile(src, dst / "live_model.json")


# Crawlers robots.txt turns away. Search engines, link previews (X, iMessage, Facebook), and AI tools that look a page up
# to answer a question and link to it (OAI-SearchBot, Claude-SearchBot, PerplexityBot) aren't here, so they stay welcome.
BLOCKED_BOTS = [
    # collect pages to train AI models; Google-Extended and Applebot-Extended don't affect search
    "GPTBot", "ClaudeBot", "anthropic-ai", "Google-Extended", "Applebot-Extended", "meta-externalagent", "Amazonbot", "Bytespider",
    "CCBot", "MistralAI-Training", "cohere-training-data-crawler", "Reflectionbot", "ElevenlabsCrawler", "AI2Bot", "PanguBot",
    # collect pages to resell or bundle into datasets
    "Diffbot", "omgili", "webzio", "webzio-extended", "ImagesiftBot", "img2dataset", "Timpibot", "ICC-Crawler", "Scrapy",
    # marketing tools that crawl whole sites
    "AhrefsBot", "SemrushBot", "MJ12bot", "DotBot", "DataForSeoBot", "BLEXBot", "PetalBot",
]


def robots(site_url: str) -> str:
    """robots.txt. It's a request that polite crawlers follow, not a lock. Content-Signal tells crawlers not named here
    the same thing: fine to use for search and AI answers, not for training."""
    named = "".join(f"User-agent: {b}\n" for b in BLOCKED_BOTS)
    return (f"{named}Disallow: /\n\n"
            "User-agent: *\nContent-Signal: search=yes, ai-input=yes, ai-train=no\nAllow: /\n\n"
            f"Sitemap: {site_url}/sitemap.xml\n")


def write_crawl_files(summaries: dict, teams: dict[str, list[str]] | None = None):
    """robots.txt, sitemap.xml (every league's views and team pages) and llms.txt (a plain-text guide for AI tools)."""
    from .share import SITE_URL
    (SITE_ROOT / "robots.txt").write_text(robots(SITE_URL))
    pages = [("", summaries.get("home", {}))] + [(f"{lg}/", summaries.get(lg, {})) for lg in LEAGUES]
    pages += [(f"{lg}/{v}/", summaries.get(lg, {})) for lg in LEAGUES for v in views(lg)]
    pages += [(f"{lg}/top25/", summaries.get(lg, {})) for lg in COLLEGE]
    pages += [(f"{lg}/team/{slug}/", summaries.get(lg, {})) for lg, slugs in (teams or {}).items() for slug in slugs]
    urls = "".join(f"  <url><loc>{SITE_URL}/{p}</loc>" + (f"<lastmod>{S['iso']}</lastmod>" if S.get("iso") else "")
                   + ("<changefreq>hourly</changefreq>" if "/team/" not in p else "<changefreq>daily</changefreq>")
                   + "</url>\n" for p, S in pages)
    (SITE_ROOT / "sitemap.xml").write_text('<?xml version="1.0" encoding="UTF-8"?>\n'
                                           f'<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n{urls}</urlset>\n')
    lines = ["# hike2vec", "",
             "> Daily NFL and Division I college football power ratings, game forecasts, quarterback and player values, team "
             "style identities, and playoff odds (the NFL playoffs and the College Football Playoff), built from play-by-play "
             "and box score data. Every forecast uses only what was known before kickoff, and "
             "the models are graded on seasons they never saw, against closing betting lines. "
             "Free, no ads, and open source.",
             "", "## Leagues", ""]
    for lg, L in LEAGUES.items():
        S = summaries.get(lg, {})
        top = ", ".join(f"{t['rank']}. {t['team']}" for t in S.get("top", []))
        lines.append(f"- [{L['name']}]({SITE_URL}/{lg}/): {L['blurb']}" + (f" Top 5 on {S['updated']}: {top}." if top else ""))
    lines += ["", "## Data (static JSON, rebuilt every morning and updated as games finish)", ""]
    for lg, L in LEAGUES.items():
        base = f"{SITE_URL}/{lg}/data"
        lines.append(f"- {L['name']}: [ratings]({base}/ratings.json) (every team: power, adjusted offense and defense, EPA per "
                     f"play, expected starting QB, SOS, playoff odds), [players]({base}/players.json), [games]({base}/games.json) "
                     f"(forecasts and results), [playoffs]({base}/playoffs.json), [backtest]({base}/backtest.json)"
                     + (f", [NFL draft prospects]({base}/prospects.json) (projected board, draft-range and NFL-regular odds)"
                        if lg in COLLEGE else ""))
    lines += ["", "## Definitions", "",
              "- Power: points better than an average team on a neutral field (0 = average; an average NFL team, or an average "
              "FBS team in college), from a blend of a linear game model and a small neural network, averaged over a round "
              "robin against every team in that reference group.",
              "- EPA: expected points added, the change in expected points across a play.",
              "- SOS: the average Power of the opponents a team has faced.",
              "- Win probabilities: P(win) = Φ(predicted margin / σ).", "",
              "## Source", "", "- [Open source: code and full method](https://github.com/mkearney/hike2vec)", ""]
    (SITE_ROOT / "llms.txt").write_text("\n".join(lines))
