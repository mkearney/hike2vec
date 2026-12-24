"""Stadium roofs and game-day weather.

Every game gets its venue's roof (indoor or open air), the venue's elevation, and the weather over the first three
and a half hours after kickoff: temperature, wind, and whether it rained or snowed. Retractable roofs count as indoor,
since they're closed when the weather is bad.

Weather comes from the nearest airport station with a long hourly record (``stations.csv.gz``, within 40 miles of the
venue). Finished games use what the station recorded. Upcoming games use an hourly forecast within a week of kickoff
and the venue's normal weather for that date and hour before that (or when no forecast is available).

The per-game table is kept in history/<league>/weather.parquet, so only new games need the station records.
"""
from __future__ import annotations

import csv
import gzip
import io
import math
import os
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from . import geo
from .config import COLLEGE, HIST, HOST_MIN_INTERVAL, RAW, current_season
from .espn import SPRING_SEASON
from .http import get, get_json

STATIONS = Path(__file__).with_name("stations.csv.gz")
OBS = RAW / "weather"
TABLE = HIST / "weather.parquet"
IEM = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"
HOST_MIN_INTERVAL.setdefault("mesonet.agron.iastate.edu", 0.6)
HOST_MIN_INTERVAL.setdefault("api.weather.gov", 0.3)
MAX_MILES = 40.0
WINDOW_H = 3.5
INDOOR_TEMP = 70.0
# ESPN's indoor flag is wrong for two NFL venues: SoFi Stadium has a fixed roof, Giants Stadium had none
INDOOR_FIX = {"SoFi Stadium": True, "Giants Stadium": False}
COLS = ["event_id", "station", "indoor", "elev", "temp", "wind", "gust", "precip", "rain", "snow", "source"]
RAIN = re.compile(r"RA|DZ|TS|UP")
SNOW = re.compile(r"SN|SG|PL|IC|GS")


# ------------------------------------------------------------------ stations
@lru_cache(maxsize=1)
def _stations() -> pd.DataFrame:
    with gzip.open(STATIONS, "rt") as f:
        return pd.DataFrame(list(csv.DictReader(f))).astype({"lat": float, "lon": float, "elev_m": float})


@lru_cache(maxsize=None)
def stations_near(loc: tuple[float, float] | None, k: int = 3) -> tuple[tuple[str, float], ...]:
    """Up to k stations within MAX_MILES of a venue, nearest first, each with its elevation in feet."""
    if not loc:
        return ()
    s = _stations()
    la1, lo1 = math.radians(loc[0]), math.radians(loc[1])
    la2, lo2 = np.radians(s["lat"].to_numpy()), np.radians(s["lon"].to_numpy())
    h = np.sin((la2 - la1) / 2) ** 2 + math.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    d = 3958.8 * 2 * np.arcsin(np.sqrt(h))
    idx = [i for i in np.argsort(d)[:k] if d[i] <= MAX_MILES]
    return tuple((s["icao"].iat[i], float(s["elev_m"].iat[i]) * 3.281) for i in idx)


def station_for(loc: tuple[float, float] | None) -> tuple[str | None, float]:
    """(nearest station, its elevation in feet), or (None, nan) when none is within MAX_MILES."""
    near = stations_near(loc)
    return near[0] if near else (None, np.nan)


def _window(season: int) -> tuple[pd.Timestamp, pd.Timestamp]:
    """The dates a season's station files cover. College's 2020 season ran into the spring of 2021."""
    end = "05-31" if COLLEGE and season == SPRING_SEASON else "02-20"
    return pd.Timestamp(f"{season}-08-15", tz="UTC"), pd.Timestamp(f"{season + 1}-{end}", tz="UTC")


def _file(folder: Path, icao: str, season: int) -> Path:
    """Where a station's season is cached. College's 2020 files have a name of their own, since older ones stop in February."""
    return folder / str(season) / f"{icao}{'-spring' if COLLEGE and season == SPRING_SEASON else ''}.csv.gz"


def _num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s.replace({"T": "0.001", "M": None}), errors="coerce")


def _url(icao: str, a: pd.Timestamp, b: pd.Timestamp) -> str:
    return (f"{IEM}?station={icao}&data=tmpf&data=sknt&data=gust&data=p01i&data=wxcodes"
            f"&year1={a.year}&month1={a.month}&day1={a.day}&year2={b.year}&month2={b.month}&day2={b.day}"
            "&tz=Etc/UTC&format=onlycomma&latlon=no&missing=M&trace=T&direct=no&report_type=3")


_failed = 0          # requests to the archive in a row that got no answer


def _ask(url: str, timeout: int) -> str:
    """The Mesonet archive's answer. When it's down, every request waits minutes for nothing, so after three in a row the
    rest of the run goes without it. Games that miss out are asked about again the next day."""
    global _failed
    if _failed >= 3:
        raise RuntimeError("skipped, since the archive isn't answering")
    try:
        text = get(url, timeout=timeout).text
    except requests.HTTPError:          # it answered: nothing for this station
        raise
    except Exception:
        _failed += 1
        raise
    _failed = 0
    return text


def backfill(icao: str, seasons) -> int:
    """Fetch several past seasons of a station's reports in one request and cache each season's window. The archive
    limits how many requests it takes, not how much each returns. Returns how many seasons were cached."""
    seasons = sorted(int(s) for s in seasons if not _file(OBS, icao, int(s)).exists())
    if not seasons:
        return 0
    a, b = _window(seasons[0])[0], _window(seasons[-1])[1]
    raw = _ask(_url(icao, a, b), timeout=300)
    head, _, body = raw.partition("\n")
    lines = np.array(body.splitlines(), dtype=object)
    valid = pd.to_datetime(pd.Series([ln.split(",", 2)[1] if ln.count(",") >= 2 else None for ln in lines], dtype=object),
                           format="%Y-%m-%d %H:%M", utc=True, errors="coerce")
    for s in seasons:
        lo, hi = _window(s)
        keep = lines[((valid >= lo) & (valid <= hi)).to_numpy()]
        _write(_file(OBS, icao, s), head + "\n" + "".join(x + "\n" for x in keep))
    return len(seasons)


def _write(path: Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    with gzip.open(tmp, "wt") as f:
        f.write(text)
    tmp.replace(path)


def observations(icao: str, season: int, refresh: bool = False) -> pd.DataFrame:
    """A station's routine hourly reports from mid-August to mid-February of a season, cached on disk."""
    path = _file(OBS, icao, season)
    if path.exists() and not refresh:
        raw = gzip.open(path, "rt").read()
    else:
        a, b = _window(season)
        b = min(b, pd.Timestamp.now(tz="UTC") + pd.Timedelta(days=1))
        raw = _ask(_url(icao, a, b), timeout=120)
        _write(path, raw)
    d = pd.read_csv(io.StringIO(raw), dtype=str)
    if not len(d) or "valid" not in d:
        return pd.DataFrame(columns=["valid", "tmpf", "sknt", "gust", "p01i", "wxcodes"])
    d["valid"] = pd.to_datetime(d["valid"], format="%Y-%m-%d %H:%M", utc=True, errors="coerce")
    for c in ("tmpf", "sknt", "gust", "p01i"):
        d[c] = _num(d[c])
    d["wxcodes"] = d["wxcodes"].where(d["wxcodes"] != "M", "")
    return d.dropna(subset=["valid"]).sort_values("valid").reset_index(drop=True)


def summarize(obs: pd.DataFrame, kick: pd.Timestamp) -> dict | None:
    """Kickoff weather from a station's reports: mean temperature (F) and wind (mph), peak gust, total
    precipitation (inches), and whether any report showed rain or snow."""
    v = obs["valid"]
    w = obs[(v >= kick - pd.Timedelta(minutes=30)) & (v <= kick + pd.Timedelta(hours=WINDOW_H))]
    w = w[w["tmpf"].notna()]
    if len(w) < 2 or w["sknt"].notna().sum() < 2:
        return None
    wind = w["sknt"].mean() * 1.151
    codes = " ".join(w["wxcodes"].fillna(""))
    return {"temp": float(w["tmpf"].mean()), "wind": float(wind),
            "gust": float(max(w["gust"].max() * 1.151, wind) if w["gust"].notna().any() else wind),
            "precip": float(w["p01i"].fillna(0).sum()), "rain": bool(RAIN.search(codes)), "snow": bool(SNOW.search(codes))}


# ------------------------------------------------------------------ archived forecasts
# What the weather service forecast for a past game the day before, from the Mesonet's archive of its GFS MOS
# (Model Output Statistics) forecasts for the same airport stations, back to 2008. Past games get these as model
# inputs instead of what the station recorded, which no forecast made before kickoff could have known. The site still
# shows the recorded weather for a finished game.
MOS = "https://mesonet.agron.iastate.edu/cgi-bin/request/mos.py"
MOS_DIR = OBS / "mos"
MOS_TABLE = HIST / "weather_mos.parquet"
MOS_COLS = ["event_id", "station", "run", "temp", "wind", "rain", "snow"]
LEAD_H = 24.0          # the newest forecast run at least this many hours before kickoff
MOS_RUNS = (0, 12)     # forecast runs kept (UTC hour)
MOS_MAX_H = 72         # forecast hours kept per run


def mos(icao: str, season: int, refresh: bool = False) -> pd.DataFrame:
    """A station's archived GFS MOS forecasts for a season's window (runs at MOS_RUNS, up to MOS_MAX_H hours out),
    cached on disk: run, valid time, temperature (F), wind (knots), 6-hour chance of precipitation (percent), and the
    conditional chances of snow and of freezing precipitation (percent)."""
    path = _file(MOS_DIR, icao, season)
    if path.exists() and not refresh:
        d = pd.read_csv(path)
    else:
        a, b = _window(season)
        b = min(b, pd.Timestamp.now(tz="UTC") + pd.Timedelta(days=1))
        raw = _ask(f"{MOS}?station={icao}&model=GFS&sts={a:%Y-%m-%dT%H:%MZ}&ets={b:%Y-%m-%dT%H:%MZ}&format=csv", timeout=300)
        d = pd.read_csv(io.StringIO(raw), dtype=str) if raw.startswith("runtime") else pd.DataFrame()
        if len(d):
            run = pd.to_datetime(d["runtime"], utc=True, format="ISO8601")    # a midnight time can come as a bare date
            ft = pd.to_datetime(d["ftime"], utc=True, format="ISO8601")
            keep = run.dt.hour.isin(MOS_RUNS) & ((ft - run) <= pd.Timedelta(hours=MOS_MAX_H))
            d = d.loc[keep].reindex(columns=["runtime", "ftime", "tmp", "wsp", "p06", "pos", "poz"])   # old runs lack pos, poz
        else:
            d = pd.DataFrame(columns=["runtime", "ftime", "tmp", "wsp", "p06", "pos", "poz"])
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
        d.to_csv(tmp, index=False, compression="gzip")
        tmp.replace(path)
    if not len(d):
        return pd.DataFrame(columns=["runtime", "ftime", "tmp", "wsp", "p06", "pos", "poz"])
    d["runtime"] = pd.to_datetime(d["runtime"], utc=True, format="ISO8601")
    d["ftime"] = pd.to_datetime(d["ftime"], utc=True, format="ISO8601")
    for c, hi in (("tmp", 130), ("wsp", 80), ("p06", 100), ("pos", 100), ("poz", 100)):
        d[c] = pd.to_numeric(d[c], errors="coerce")
        d[c] = d[c].where(d[c].between(-60, hi))        # the archive writes missing values as 999 and the like
    return d


def mos_summary(m: pd.DataFrame, kick: pd.Timestamp, lead_h: float = LEAD_H) -> dict | None:
    """The game window as forecast by the newest run at least lead_h hours before kickoff: mean temperature and wind
    (mph), the chance of rain, and the chance of snow (freezing rain counts as snow, as in the station records). The
    6-hour chances of precipitation that overlap the window are combined as if independent."""
    runs = m.loc[m["runtime"] <= kick - pd.Timedelta(hours=lead_h), "runtime"]
    if not len(runs):
        return None
    f = m[m["runtime"] == runs.max()]
    end = kick + pd.Timedelta(hours=WINDOW_H)
    w = f[(f["ftime"] >= kick - pd.Timedelta(hours=1.5)) & (f["ftime"] <= end + pd.Timedelta(hours=1.5))]
    w = w[w["tmp"].notna() & w["wsp"].notna()]
    if not len(w):
        return None
    p = f[(f["ftime"] > kick) & (f["ftime"] - pd.Timedelta(hours=6) < end) & f["p06"].notna()]
    pop = float(1 - np.prod(1 - p["p06"].to_numpy(float) / 100)) if len(p) else np.nan
    if np.isnan(pop):
        return None
    cold = w[["pos", "poz"]].fillna(0).sum(axis=1).clip(0, 100).mean() / 100
    return {"run": runs.max(), "temp": float(w["tmp"].mean()), "wind": float(w["wsp"].mean() * 1.151),
            "rain": pop * (1 - cold), "snow": pop * cold}


def build_mos(g: pd.DataFrame, events: dict | None = None, workers: int = 3) -> pd.DataFrame:
    """The archived day-before forecast for every finished open-air game in g that MOS_TABLE lacks, added to it. A
    game takes the nearest of its stations (up to three) that has a forecast for it; a game none has keeps no row."""
    from concurrent.futures import ThreadPoolExecutor
    old = pd.read_parquet(MOS_TABLE) if MOS_TABLE.exists() else pd.DataFrame(columns=MOS_COLS)
    v = venue_info(g, events)
    todo = v[v["home_pts"].notna() & ~v["indoor"] & ~v["event_id"].astype(str).isin(set(old["event_id"].astype(str)))]
    if not len(todo):
        return old
    cur = current_season()
    got: dict[str, dict] = {}
    cache: dict = {}

    def load(key):
        st, season = key
        try:
            return key, mos(st, season, refresh=season >= cur)
        except Exception as e:
            print(f"  forecast archive {st} {season}: {e}")
            return key, None
    for k in range(3):
        left = todo[[str(e) not in got and len(n) > k for e, n in zip(todo["event_id"], todo["near"])]]
        if not len(left):
            break
        keys = sorted({(n[k], int(s_)) for n, s_ in zip(left["near"], left["season"])} - set(cache))
        with ThreadPoolExecutor(workers) as ex:
            cache.update(dict(ex.map(load, keys)))
        for r in left.itertuples(index=False):
            m = cache.get((r.near[k], int(r.season)))
            if m is None or not len(m):
                continue
            t = pd.Timestamp(r.date)
            x = mos_summary(m, t.tz_convert("UTC") if t.tzinfo else t.tz_localize("UTC"))
            if x:
                got[str(r.event_id)] = {"event_id": str(r.event_id), "station": r.near[k], **x}
    new = pd.DataFrame(list(got.values()), columns=MOS_COLS)
    out = pd.concat([old, new], ignore_index=True).drop_duplicates("event_id", keep="last").astype({"event_id": str})
    MOS_TABLE.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(MOS_TABLE, index=False)
    return out


# ------------------------------------------------------------------ venues
def venue_info(g: pd.DataFrame, events: dict[int, list[dict]] | None = None) -> pd.DataFrame:
    """Per game: location, roof (indoor), nearest station and its elevation. ESPN's schedule flags indoor venues;
    a game without a flag takes its home team's latest flagged home venue."""
    ind = {}
    for evs in (events or {}).values():
        for e in evs:
            if e.get("indoor") is not None:
                ind[str(e["event_id"])] = bool(INDOOR_FIX.get(e.get("venue"), e["indoor"]))
    g = g.copy()
    g["indoor"] = g["event_id"].astype(str).map(ind)
    if "venue" in g:
        fix = g["venue"].map(INDOOR_FIX)
        g["indoor"] = fix.where(fix.notna(), g["indoor"])
    # home teams' usual roof for games ESPN didn't flag
    g = g.sort_values("date")
    home = g[~g["neutral"].astype(bool) & g["indoor"].notna()]
    usual = home.groupby("home_id")["indoor"].last()
    miss = g["indoor"].isna()
    g.loc[miss, "indoor"] = g.loc[miss, "home_id"].map(usual).where(~g.loc[miss, "neutral"].astype(bool))
    g["indoor"] = g["indoor"].fillna(False).astype(bool)
    st = g.get("state", pd.Series(None, index=g.index))
    locs = [geo.venue_loc(h, s, n, c, t) for h, s, n, c, t in zip(g["home_id"], g["season"], g["neutral"], g["city"], st)]
    g["loc"] = locs
    g["near"] = [tuple(a for a, _ in stations_near(tuple(x) if x else None)) for x in locs]
    se = [station_for(tuple(x) if x else None) for x in locs]
    g["station"] = [a for a, _ in se]
    g["elev"] = [b for _, b in se]
    return g


# ------------------------------------------------------------------ history
def build(g: pd.DataFrame, events: dict | None = None, refresh_season: int | None = None, workers: int = 3) -> pd.DataFrame:
    """Observed kickoff weather for every finished game in g that the stored table lacks, added to the table."""
    from concurrent.futures import ThreadPoolExecutor
    old = pd.read_parquet(TABLE) if TABLE.exists() else pd.DataFrame(columns=COLS)
    v = venue_info(g, events)
    done = v[v["home_pts"].notna()]
    todo = done[~done["event_id"].astype(str).isin(set(old["event_id"].astype(str)))]
    if not len(todo):
        return old
    cur = current_season() if refresh_season is None else refresh_season
    obs: dict = {}

    def load(key):
        st, season = key
        try:
            return key, observations(st, int(season), refresh=int(season) >= cur)
        except Exception as e:
            print(f"  weather {st} {season}: {e}")
            return key, None
    rows = {}
    for r in todo.itertuples(index=False):
        rows[str(r.event_id)] = {"event_id": str(r.event_id), "station": r.station, "indoor": bool(r.indoor),
                                 "elev": r.elev, "temp": np.nan, "wind": np.nan, "gust": np.nan, "precip": np.nan,
                                 "rain": False, "snow": False, "source": "indoor" if r.indoor else "none"}
    out_air = todo[~todo["indoor"]]
    # the nearest station first; the next nearest for games it has no reports for
    for k in range(3):
        left = out_air[[rows[str(e)]["source"] == "none" for e in out_air["event_id"]]]
        left = left[[len(n) > k for n in left["near"]]]
        if not len(left):
            break
        keys = sorted({(n[k], int(s_)) for n, s_ in zip(left["near"], left["season"])} - set(obs))
        past: dict[str, list[int]] = {}
        for st, season in keys:
            if season < cur:
                past.setdefault(st, []).append(season)
        for st, ss in past.items():
            if len([x for x in ss if not _file(OBS, st, x).exists()]) > 2:
                try:
                    backfill(st, ss)
                except Exception as e:
                    print(f"  weather {st}: {e}")
        with ThreadPoolExecutor(workers) as ex:
            obs.update(dict(ex.map(load, keys)))
        for r in left.itertuples(index=False):
            o = obs.get((r.near[k], int(r.season)))
            if o is None or not len(o):
                continue
            t = pd.Timestamp(r.date)
            s_ = summarize(o, t.tz_convert("UTC") if t.tzinfo else t.tz_localize("UTC"))
            if s_:
                rows[str(r.event_id)].update(s_, source="observed", station=r.near[k])
    season_of = dict(zip(todo["event_id"].astype(str), todo["season"].astype(int)))
    rows = [x for x in rows.values() if not (x["source"] == "none" and (_failed or season_of[x["event_id"]] >= cur))]
    new = pd.DataFrame(rows, columns=COLS)
    out = pd.concat([old, new], ignore_index=True).drop_duplicates("event_id", keep="last")
    out = out.astype({"event_id": str, "indoor": bool, "rain": bool, "snow": bool})
    TABLE.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(TABLE, index=False)
    return out


# ------------------------------------------------------------------ normals
NORMALS = HIST / "weather_normals.parquet"
WEEKS = 30         # weeks after August 15 that a season's games span


def _bucket(local_hour) -> np.ndarray:
    """Kickoff time of day at the venue: 0 before 3 pm, 1 from 3 to 6 pm, 2 after 6 pm (solar time)."""
    h = np.asarray(local_hour, float)
    return np.where(h < 15, 0, np.where(h < 18, 1, 2))


def _week(t: pd.Series, season) -> np.ndarray:
    start = pd.to_datetime(pd.Series(season).astype(int).astype(str) + "-08-15", utc=True).to_numpy()
    return np.clip(((t.to_numpy() - start) / np.timedelta64(7, "D")).astype(int), 0, WEEKS - 1)


def build_normals(stations: list[tuple[str, float]], seasons, min_seasons: int = 5) -> pd.DataFrame:
    """Each station's typical weather by week of the season and kickoff time of day, from every cached season of
    its reports: mean temperature and wind over a game window, and the share of windows with rain or snow."""
    rows = []
    for icao, lon in stations:
        frames = []
        for s in seasons:
            if not _file(OBS, icao, s).exists():
                continue
            o = observations(icao, s)
            o = o[o["valid"] < pd.Timestamp(f"{s + 1}-02-20", tz="UTC")]      # one spring isn't enough for a normal
            if not len(o):
                continue
            o["season"] = s
            frames.append(o)
        if len(frames) < min_seasons:
            continue
        o = pd.concat(frames, ignore_index=True)
        o = o[o["tmpf"].notna()]
        local = (o["valid"].dt.hour + o["valid"].dt.minute / 60 + lon / 15) % 24
        o = o[(local >= 11) & (local < 24)]
        local = local[o.index]
        o = o.assign(bucket=_bucket(local), week=_week(o["valid"], o["season"]),
                     rain=o["wxcodes"].str.contains(RAIN.pattern, regex=True), snow=o["wxcodes"].str.contains(SNOW.pattern, regex=True),
                     wind=o["sknt"] * 1.151)
        n = o.groupby(["week", "bucket"]).agg(temp=("tmpf", "mean"), wind=("wind", "mean"), rain=("rain", "mean"),
                                              snow=("snow", "mean"), n=("tmpf", "size")).reset_index()
        # a game window is several hours: a rain or snow report in any of them counts, so scale hourly shares up
        n["rain"] = 1 - (1 - n["rain"]) ** 4
        n["snow"] = 1 - (1 - n["snow"]) ** 4
        n["station"] = icao
        rows.append(n)
    out = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=["station", "week", "bucket", "temp", "wind", "rain", "snow", "n"])
    # smooth across neighboring weeks
    out = out.sort_values(["station", "bucket", "week"])
    for c in ("temp", "wind", "rain", "snow"):
        out[c] = out.groupby(["station", "bucket"])[c].transform(lambda x: x.rolling(3, center=True, min_periods=1).mean())
    return out[["station", "week", "bucket", "temp", "wind", "rain", "snow"]].reset_index(drop=True)


def lookup_normals(nrm: pd.DataFrame, station, date, season, lon) -> pd.DataFrame:
    """Normal temperature, wind, rain and snow chances for each (station, kickoff time, season, venue longitude)."""
    t = pd.to_datetime(pd.Series(date), utc=True)
    q = pd.DataFrame({"station": list(station), "week": _week(t, season),
                      "bucket": _bucket((t.dt.hour + t.dt.minute / 60 + 1.5 + np.asarray(lon, float) / 15) % 24)})
    return q.merge(nrm, on=["station", "week", "bucket"], how="left")[["temp", "wind", "rain", "snow"]]


# ------------------------------------------------------------------ forecasts
NWS = "https://api.weather.gov"
FORECAST_DAYS = 6.5
_RAIN_WORDS = re.compile(r"rain|shower|thunder|drizzle", re.I)
_SNOW_WORDS = re.compile(r"snow|sleet|flurr|ice|wintry", re.I)


FORECASTS = OBS / "forecast"
FORECAST_TTL_H = 3.0          # live mode reruns the pipeline after every final; one fetch per venue every 3 hours


@lru_cache(maxsize=None)
def _hourly_url(lat: float, lon: float) -> str | None:
    from .http import cached_json
    try:
        js = cached_json(f"{NWS}/points/{lat:.4f},{lon:.4f}", FORECASTS / "points" / f"{lat:.4f}_{lon:.4f}.json.gz")
        return js["properties"]["forecastHourly"]
    except Exception:
        return None


@lru_cache(maxsize=None)
def _hourly(url: str) -> pd.DataFrame | None:
    import time
    from .http import cached_json
    path = FORECASTS / "hourly" / (re.sub(r"[^A-Za-z0-9]+", "_", url.split("/gridpoints/")[-1]) + ".json.gz")
    fresh = path.exists() and time.time() - path.stat().st_mtime < FORECAST_TTL_H * 3600
    try:
        p = cached_json(url, path, refresh=not fresh)["properties"]["periods"]
    except Exception:
        return None
    d = pd.DataFrame(p)
    d["t"] = pd.to_datetime(d["startTime"], utc=True)
    d["temp"] = pd.to_numeric(d["temperature"], errors="coerce")
    d["wind"] = d["windSpeed"].astype(str).str.findall(r"\d+").map(lambda x: np.mean([float(v) for v in x]) if x else np.nan)
    d["pop"] = d["probabilityOfPrecipitation"].map(lambda x: (x or {}).get("value") or 0) / 100
    return d


def forecast(loc: tuple[float, float] | None, kick: pd.Timestamp) -> dict | None:
    """Hourly forecast over a game's window, for US venues within FORECAST_DAYS of kickoff: temperature, wind,
    and the chances of rain and of snow."""
    now = pd.Timestamp.now(tz="UTC")
    if not loc or kick < now - pd.Timedelta(hours=1) or kick > now + pd.Timedelta(days=FORECAST_DAYS):
        return None
    url = _hourly_url(round(loc[0], 4), round(loc[1], 4))
    d = _hourly(url) if url else None
    if d is None or not len(d):
        return None
    w = d[(d["t"] >= kick - pd.Timedelta(minutes=30)) & (d["t"] <= kick + pd.Timedelta(hours=WINDOW_H))]
    if not len(w):
        return None
    txt = " ".join(w["shortForecast"].astype(str))
    pop = float(w["pop"].max())
    snow = pop if _SNOW_WORDS.search(txt) else 0.0
    rain = pop if _RAIN_WORDS.search(txt) else (0.0 if snow else pop / 2)
    return {"temp": float(w["temp"].mean()), "wind": float(w["wind"].mean()), "rain": rain, "snow": snow}


# ------------------------------------------------------------------ model inputs
# What the totals model sees: open air or not; degrees below 45F and above 80F, per 10; wind above 5 mph, per 10 mph;
# rain and snow (observed: 0 or 1; forecast: the chance); the venue's elevation in thousands of feet. Indoors, weather
# terms are zero.
WX = ["out", "cold", "hot", "wind", "rain", "snow", "elev_k"]
DEFAULT = {"temp": 60.0, "wind": 8.0, "rain": 0.1, "snow": 0.0}


def features(w: pd.DataFrame) -> pd.DataFrame:
    """The WX columns from a frame with indoor, temp, wind, rain, snow and elev (feet)."""
    out = (~w["indoor"].fillna(False).astype(bool)).astype(float)
    temp = w["temp"].astype(float).fillna(DEFAULT["temp"]).where(out > 0, INDOOR_TEMP)
    wind = w["wind"].astype(float).fillna(DEFAULT["wind"]).where(out > 0, 0.0)
    return pd.DataFrame({"out": out, "cold": np.clip(45 - temp, 0, None) / 10, "hot": np.clip(temp - 80, 0, None) / 10,
                         "wind": np.clip(wind - 5, 0, None) / 10,
                         "rain": w["rain"].astype(float).fillna(DEFAULT["rain"]) * out,
                         "snow": w["snow"].astype(float).fillna(DEFAULT["snow"]) * out,
                         "elev_k": w["elev"].astype(float).fillna(500.0) / 1000}, index=w.index)


def game_weather(games: pd.DataFrame, events: dict | None = None, offline: bool = False) -> pd.DataFrame:
    """Kickoff conditions for every game, as model inputs: for finished games the archived day-before forecast
    (build_mos), for games within FORECAST_DAYS the current forecast, and the venue's normals otherwise. One row per
    game with event_id, indoor, elev, temp, wind, rain, snow and source (archive, observed, forecast, normal or
    indoor; "observed" means no archived forecast, so the inputs are halfway between the normals and the record),
    plus obs_temp, obs_wind, obs_rain and obs_snow, what the station recorded, which the site shows."""
    done = games[games["home_pts"].notna()]
    if offline or not len(done):
        tab = pd.read_parquet(TABLE) if TABLE.exists() else pd.DataFrame(columns=COLS)
    else:
        try:
            tab = build(done, events)
        except Exception as e:   # the station archive is down: carry on with what's stored
            print(f"  weather: {e!r}")
            tab = pd.read_parquet(TABLE) if TABLE.exists() else pd.DataFrame(columns=COLS)
    v = venue_info(games, events)
    v["event_id"] = v["event_id"].astype(str)
    v["lon"] = [x[1] if x else np.nan for x in v["loc"]]
    nrm = pd.read_parquet(NORMALS) if NORMALS.exists() else pd.DataFrame(columns=["station", "week", "bucket", "temp", "wind", "rain", "snow"])
    n = lookup_normals(nrm, v["station"], v["date"], v["season"], v["lon"].fillna(-90))
    n.index = v.index
    out = pd.DataFrame({"event_id": v["event_id"], "indoor": v["indoor"], "elev": v["elev"], "temp": n["temp"],
                        "wind": n["wind"], "rain": n["rain"], "snow": n["snow"], "source": "normal"})
    out.loc[out["indoor"], "source"] = "indoor"
    # each team's home climate: its home station's normal for this game's date and time of day (a dome is 70 degrees)
    H = homes(v)
    for s, col in (("a", "home_id"), ("b", "away_id")):
        h = v[[col, "season"]].rename(columns={col: "team"}).merge(H, on=["team", "season"], how="left")
        hn = lookup_normals(nrm, h["h_station"], v["date"].to_numpy(), v["season"].to_numpy(), h["h_lon"].fillna(-90))
        out[f"{s}_clim"] = np.where(h["h_indoor"].to_numpy(float) > 0.5, INDOOR_TEMP, hn["temp"].to_numpy(float))
    obs = tab[tab["source"] == "observed"].astype({"event_id": str}).set_index("event_id")
    have = out["event_id"].isin(obs.index) & ~out["indoor"]
    # what the station recorded, for the site to show; the model inputs come next
    for c in ("temp", "wind", "rain", "snow"):
        out["obs_" + c] = np.nan
        out.loc[have, "obs_" + c] = out.loc[have, "event_id"].map(obs[c]).astype(float).to_numpy()
    # a finished game's inputs are what was forecast the day before (the forecast archive), so the backtest knows no
    # more than a forecast made before kickoff. Without an archived forecast: halfway between the venue's normals and
    # what the station recorded.
    arc = pd.read_parquet(MOS_TABLE).astype({"event_id": str}).set_index("event_id") if MOS_TABLE.exists() else None
    if not offline and len(done):
        try:
            arc = build_mos(done, events).astype({"event_id": str}).set_index("event_id")
        except Exception as e:   # the archive is down: carry on with what's stored
            print(f"  forecast archive: {e!r}")
    fc = out["event_id"].isin(arc.index) & ~out["indoor"] if arc is not None else pd.Series(False, index=out.index)
    for c in ("temp", "wind", "rain", "snow"):
        mid = (out.loc[have, c].astype(float) + out.loc[have, "obs_" + c]) / 2
        out.loc[have, c] = mid.where(mid.notna(), out.loc[have, "obs_" + c])
        if fc.any():
            out.loc[fc, c] = out.loc[fc, "event_id"].map(arc[c]).astype(float).to_numpy()
    out.loc[have, "source"] = "observed"
    if fc.any():
        out.loc[fc, "source"] = "archive"
    if not offline:
        up = v["home_pts"].isna().to_numpy() & ~out["indoor"].to_numpy()
        for i in np.flatnonzero(up):
            r = v.iloc[i]
            t = pd.Timestamp(r["date"])
            f = forecast(tuple(r["loc"]) if r["loc"] else None, t.tz_convert("UTC") if t.tzinfo else t.tz_localize("UTC"))
            if f:
                for c in ("temp", "wind", "rain", "snow"):
                    out.iat[i, out.columns.get_loc(c)] = f[c]
                out.iat[i, out.columns.get_loc("source")] = "forecast"
    return out.reset_index(drop=True)


def homes(v: pd.DataFrame) -> pd.DataFrame:
    """Each team-season's home, from venue_info rows: its usual station and longitude, and whether it plays indoors."""
    h = v[~v["neutral"].astype(bool)]
    h = pd.DataFrame({"team": h["home_id"], "season": h["season"], "station": h["station"],
                      "lon": [x[1] if x else np.nan for x in h["loc"]], "indoor": h["indoor"].astype(float)})
    return h.groupby(["team", "season"]).agg(
        h_station=("station", lambda s: s.mode().iat[0] if s.notna().any() else None),
        h_lon=("lon", "median"), h_indoor=("indoor", "mean")).reset_index()


def attach(t: pd.DataFrame, gw: pd.DataFrame) -> pd.DataFrame:
    """Add the WX columns, the raw conditions (prefixed wx_), and the MATCHUP inputs to a table with event_id."""
    g = gw.drop_duplicates("event_id").set_index("event_id")
    key = t["event_id"].astype(str)
    raw = pd.DataFrame({c: key.map(g[c]).to_numpy() for c in ("indoor", "elev", "temp", "wind", "rain", "snow")}, index=t.index)
    raw["indoor"] = raw["indoor"].fillna(False).astype(bool)
    f = features(raw)
    drop = (WX + MATCHUP + ["wx_" + c for c in ("indoor", "temp", "wind", "rain", "snow", "source")] + ["a_clim", "b_clim"]
            + ["wxo_" + c for c in ("temp", "wind", "rain", "snow")])
    t = t.drop(columns=[c for c in drop if c in t])
    t = pd.concat([t, f], axis=1)
    for c in ("indoor", "temp", "wind", "rain", "snow"):
        t["wx_" + c] = raw[c].to_numpy()
    t["wx_source"] = key.map(g["source"]).to_numpy()
    for c in ("temp", "wind", "rain", "snow"):        # what the station recorded (shown on the site, never an input)
        t["wxo_" + c] = key.map(g["obs_" + c]).to_numpy(float) if "obs_" + c in g else np.nan
    for s in ("a", "b"):
        t[f"{s}_clim"] = key.map(g[f"{s}_clim"]).to_numpy(float) if f"{s}_clim" in g else np.nan
    if all(f"{s}_{c}_{k}" in t for s in "ab" for p in ("", "p_") for c in (f"{p}pass", f"{p}rush") for k in "od"):
        t = pd.concat([t, matchup(t)], axis=1)
    return t


# The college linear model's weather inputs (research/weather.md). The NFL tests found nothing worth adding.
MATCHUP = ["d_coldshock", "d_heatshock", "wind_pass", "wind_rush"]


def matchup(t: pd.DataFrame) -> pd.DataFrame:
    """How far each team is from its home climate, home minus away: per 10 degrees colder (or warmer) than its home's
    normal for that date and time of day, indoors counting as 70. And the wind (as in WX) times the home side's
    passing and running edges, this season's ratings blended with last season's by games played."""
    out = t["out"].to_numpy(float)
    temp = np.where(out > 0, pd.to_numeric(t["wx_temp"], errors="coerce").fillna(DEFAULT["temp"]).to_numpy(float), INDOOR_TEMP)
    shock = {}
    for s in ("a", "b"):
        h = pd.to_numeric(t[f"{s}_clim"], errors="coerce").to_numpy(float)
        h = np.where(np.isnan(h), temp, h)          # home climate unknown: no shock
        shock[s] = (np.clip(h - temp, 0, None) / 10, np.clip(temp - h, 0, None) / 10)
    g = np.clip((t["a_gp"].to_numpy(float) + t["b_gp"].to_numpy(float)) / 2 / 12.0, 0, 1)

    def edge(c):
        net = lambda p: ((t[f"a_{p}{c}_o"] - t[f"a_{p}{c}_d"]) - (t[f"b_{p}{c}_o"] - t[f"b_{p}{c}_d"])).to_numpy(float)  # noqa: E731
        return g * net("") + (1 - g) * net("p_")
    wind = t["wind"].to_numpy(float)
    return pd.DataFrame({"d_coldshock": shock["a"][0] - shock["b"][0], "d_heatshock": shock["a"][1] - shock["b"][1],
                         "wind_pass": wind * edge("pass"), "wind_rush": wind * edge("rush")}, index=t.index).fillna(0.0)
