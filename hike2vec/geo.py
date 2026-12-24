"""Stadium locations (lat, lon) for travel distance.

NFL: keyed by ESPN team id, with the years a team played elsewhere, plus the neutral and international cities that
have hosted games. College: each team's home is the city where it played most of its home games that season,
geocoded from an offline table of US cities (downloaded once and cached), and neutral sites are geocoded the same
way.
"""
from __future__ import annotations

import csv
import io
import math
from collections import Counter
from functools import lru_cache

from .config import COLLEGE, RAW

HOME = {
    "1": (33.755, -84.401), "2": (42.774, -78.787), "3": (41.862, -87.617), "4": (39.095, -84.516),
    "5": (41.506, -81.700), "6": (32.748, -97.093), "7": (39.744, -105.020), "8": (42.340, -83.046),
    "9": (44.501, -88.062), "10": (36.166, -86.771), "11": (39.760, -86.164), "12": (39.049, -94.484),
    "13": (36.091, -115.184), "14": (33.953, -118.339), "15": (25.958, -80.239), "16": (44.974, -93.258),
    "17": (42.091, -71.264), "18": (29.951, -90.081), "19": (40.813, -74.074), "20": (40.813, -74.074),
    "21": (39.901, -75.168), "22": (33.528, -112.263), "23": (40.447, -80.016), "24": (33.953, -118.339),
    "25": (37.403, -121.970), "26": (47.595, -122.332), "27": (27.976, -82.503), "28": (38.908, -76.864),
    "29": (35.226, -80.853), "30": (30.324, -81.637), "33": (39.278, -76.623), "34": (29.685, -95.411),
}
# (team id, last season there) -> location before the move
MOVED = {("14", 2015): (38.633, -90.188),   # Rams: St. Louis through 2015
         ("24", 2016): (32.783, -117.120),  # Chargers: San Diego through 2016
         ("13", 2019): (37.752, -122.201),  # Raiders: Oakland through 2019
         ("25", 2013): (37.714, -122.386)}  # 49ers: Candlestick Park through 2013
CITY = {
    "London": (51.556, -0.280), "Mexico City": (19.303, -99.150), "Toronto": (43.641, -79.389),
    "Munich": (48.219, 11.625), "Frankfurt": (50.069, 8.646), "Sao Paulo": (-23.545, -46.474),
    "São Paulo": (-23.545, -46.474), "Dublin": (53.335, -6.228), "Madrid": (40.453, -3.688),
    "Berlin": (52.515, 13.239), "Melbourne": (-37.821, 144.983), "Rio de Janeiro": (-22.912, -43.230),
    "New Orleans": HOME["18"], "Miami Gardens": HOME["15"], "Miami": HOME["15"], "Glendale": HOME["22"],
    "Houston": HOME["34"], "Atlanta": HOME["1"], "Minneapolis": HOME["16"], "Santa Clara": HOME["25"],
    "Indianapolis": HOME["11"], "Arlington": HOME["6"], "Tampa": HOME["27"], "Inglewood": HOME["14"],
    "Las Vegas": HOME["13"], "East Rutherford": HOME["19"], "Detroit": HOME["8"], "Jacksonville": HOME["30"],
    "Canton": (40.821, -81.398), "Honolulu": (21.373, -157.930), "Pasadena": (34.161, -118.168),
    "Ann Arbor": (42.266, -83.749), "Tempe": (33.426, -111.933), "Carson": (33.864, -118.261),
    # college home and bowl cities the US cities table doesn't have
    "USAF Academy": (38.997, -104.844), "Moon Township": (40.520, -80.216), "Foxborough": (42.091, -71.264),
    "Brookville": (40.817, -73.593), "Landover": HOME["28"], "Nassau": (25.045, -77.367), "Sydney": (-33.847, 151.063),
}


CITIES_URL = "https://raw.githubusercontent.com/kelvins/US-Cities-Database/main/csv/us_cities.csv"
COLLEGE_HOMES: dict[str, dict[int, tuple[float, float]]] = {}   # team -> season -> location (set by the pipeline)


@lru_cache(maxsize=1)
def _cities() -> dict[tuple[str, str], tuple[float, float]]:
    path = RAW / "us_cities.csv"
    if not path.exists():
        from .http import get
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(get(CITIES_URL).content)
    out = {}
    for r in csv.DictReader(io.StringIO(path.read_text(encoding="utf8"))):
        out.setdefault((r["CITY"].lower(), r["STATE_CODE"].lower()), (float(r["LATITUDE"]), float(r["LONGITUDE"])))
    return out


@lru_cache(maxsize=None)
def geocode(city: str | None, state: str | None):
    if not isinstance(city, str) or not city:
        return None
    state = state if isinstance(state, str) else None
    if city in CITY and not state:
        return CITY[city]
    c, st = city.strip().lower(), (state or "").strip().lower()
    try:
        table = _cities()
    except Exception:
        return CITY.get(city)
    for cand in (c, c.replace("st. ", "saint "), c.replace("saint ", "st. "), c.replace("ft. ", "fort "),
                 c.replace("mt. ", "mount "), c.replace("-", " "), c.split(",")[0], c.split("/")[0].strip()):
        if (cand, st) in table:
            return table[(cand, st)]
    return CITY.get(city)


def set_college_homes(games) -> None:
    """Each team's most common home city per season, from games with home_id, season, neutral, city and state."""
    cnt: dict[tuple[str, int], Counter] = {}
    for r in games[~games["neutral"].astype(bool)][["home_id", "season", "city", "state"]].itertuples(index=False):
        if isinstance(r.city, str) and r.city:
            cnt.setdefault((r.home_id, int(r.season)), Counter())[(r.city, r.state)] += 1
    COLLEGE_HOMES.clear()
    for (t, s), c in cnt.items():
        for (city, state), _ in c.most_common():
            loc = geocode(city, state)
            if loc:
                COLLEGE_HOMES.setdefault(t, {})[s] = loc
                break


def home_loc(team: str, season: int):
    if COLLEGE:
        h = COLLEGE_HOMES.get(team)
        if not h:
            return None
        past = [s for s in h if s <= season]
        return h[max(past)] if past else h[min(h)]
    for (t, last), loc in MOVED.items():
        if t == team and season <= last:
            return loc
    return HOME.get(team)


def venue_loc(home: str, season: int, neutral: bool, city: str | None, state: str | None = None):
    if neutral and city:
        if COLLEGE:
            loc = geocode(city, state)
            if loc:
                return loc
        elif city in CITY:
            return CITY[city]
    return home_loc(home, season)


def moved(home: str, season: int, city: str | None) -> bool:
    """NFL: whether a game was played in some other city than the home team's. ESPN leaves its neutral flag off 19 of
    these: London and Toronto through 2013, and games moved by snow, wildfires, a hurricane, or COVID rules."""
    return city in CITY and miles(CITY[city], home_loc(home, season)) > 60


def miles(a, b) -> float:
    if not a or not b:
        return 0.0
    la1, lo1, la2, lo2 = map(math.radians, (a[0], a[1], b[0], b[1]))
    h = math.sin((la2 - la1) / 2) ** 2 + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2
    return 3958.8 * 2 * math.asin(math.sqrt(h))
