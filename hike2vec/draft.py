"""NFL draft data and college player bios from ESPN's public core API (college football only).

* Every NFL draft since 2009: each pick (overall, round, team) and every prospect ESPN listed that year, drafted or
  not, with ESPN's pre-draft overall rank, position rank and grade, and the combine measurements. Each prospect
  carries the player's college athlete id, so a pick links exactly to the college box scores, and the NFL id (the same number
  for recent players, a different one for many older ones) links the player to NFL box scores.
* College bios: position, listed height and weight, and class for every player with real production, as ESPN lists them
  today. Birth dates come along, but ESPN fills them in only for players who turn pro.

Everything is cached (gzip JSON) under data/cfb/raw/; a compact copy of what the models use is committed in
history/cfb/ so a fresh checkout doesn't refetch tens of thousands of bios.
"""
from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from pathlib import Path

from .config import HIST, RAW
from .http import get_json, read_gz, write_gz

CORE = "https://sports.core.api.espn.com/v2/sports/football/leagues"
DRAFT_DIR = RAW / "draft"
BIO_DIR = RAW / "athletes"
BIOS = HIST / "bios.parquet"


def _hist(kind: str, year: int) -> Path:
    """The committed copy of one year of a table (history/cfb/<kind>/<year>.parquet): one file per year, so a daily
    run rewrites only the current year's."""
    return HIST / kind / f"{year}.parquet"


def _keep(kind: str, year: int, df: pd.DataFrame, cols: list[str] | None = None):
    path = _hist(kind, year)
    path.parent.mkdir(parents=True, exist_ok=True)
    (df[[c for c in cols if c in df]] if cols else df).to_parquet(path, index=False)


def _years(one, years, refresh_last: bool) -> pd.DataFrame:
    """``one`` year's table for each of the years, the last one fetched again if asked. If ESPN is down, that one is the
    saved copy, so a short outage doesn't leave the site with an old board."""
    out = []
    for y in years:
        again = refresh_last and y == max(years)
        try:
            out.append(one(y, refresh=again))
        except Exception as e:
            if not again:
                raise
            print(f"  {one.__name__} {y}: using the saved copy ({e})")
            out.append(one(y))
    return pd.concat(out, ignore_index=True)


DRAFT_COLS = ["year", "athlete_id", "nfl_id", "name", "pos", "overall", "round", "espn_ovr", "espn_pos_rk", "espn_grade",
              "ht_draft", "wt_draft"]
FIRST_DRAFT = 2009


def _id(ref: str | None, key: str) -> str | None:
    m = re.search(rf"/{key}/(\d+)", ref or "")
    return m.group(1) if m else None


def _https(ref: str) -> str:
    return ref.replace("http://", "https://", 1)


def _items(url: str) -> list[str]:
    out, page = [], 1
    while True:
        d = get_json(f"{url}{'&' if '?' in url else '?'}limit=1000&page={page}")
        out += [x["$ref"] for x in d.get("items", [])]
        if page >= d.get("pageCount", 1):
            return out
        page += 1


def _attr(x: dict) -> dict:
    a = {v.get("name"): v.get("value") for v in x.get("attributes") or []}
    zero_none = lambda v: None if v in (None, 0, 0.0) else float(v)  # noqa: E731
    return {"espn_ovr": zero_none(a.get("overall")), "espn_pos_rk": zero_none(a.get("rank")), "espn_grade": zero_none(a.get("grade")),
            "forty": zero_none(a.get("speed")), "vertical": zero_none(a.get("combine_vertical")),
            "broad": zero_none(a.get("combine_broad")), "bench": zero_none(a.get("combine_bench")),
            "combine": bool(a.get("attendedCombine"))}


def draft_year(year: int, refresh: bool = False, workers: int = 8) -> pd.DataFrame:
    """Every prospect ESPN listed for one draft, with the pick each one went at (None if undrafted)."""
    path = DRAFT_DIR / f"{year}.json.gz"
    if not refresh:
        if path.exists():
            d = pd.DataFrame(read_gz(path))
            if not _hist("draft", year).exists():
                _keep("draft", year, d, DRAFT_COLS)
            return d
        if _hist("draft", year).exists():                   # the committed copy, on a fresh checkout
            return pd.read_parquet(_hist("draft", year))
    picks = {}
    for r in get_json(f"{CORE}/nfl/seasons/{year}/draft/rounds?limit=20").get("items", []):
        for p in r.get("picks", []):
            did = _id((p.get("athlete") or {}).get("$ref"), "athletes")
            if did and (p.get("status") or {}).get("name", "SELECTION_MADE") == "SELECTION_MADE":
                picks[did] = {"overall": p.get("overall"), "round": p.get("round"), "nfl_team": _id((p.get("team") or {}).get("$ref"), "teams")}
    refs = _items(f"{CORE}/nfl/seasons/{year}/draft/athletes")

    def one(ref):
        try:
            x = get_json(_https(ref))
        except Exception as e:
            print(f"  draft athlete {ref}: {e}")
            return None
        did = str(x.get("id"))
        # the NFL id is in the player-card link; for older players it differs from the college id
        nfl = next((m.group(1) for ln in x.get("links") or [] for m in [re.search(r"/nfl/player/_/id/(\d+)", ln.get("href", ""))] if m), None)
        return {"year": year, "draft_id": did, "athlete_id": _id((x.get("athlete") or {}).get("$ref"), "athletes"), "nfl_id": nfl,
                "name": x.get("displayName"), "pos": (x.get("position") or {}).get("abbreviation"),
                "college_id": _id((x.get("college") or {}).get("$ref"), "colleges"),
                "ht_draft": x.get("height"), "wt_draft": x.get("weight"), **_attr(x), **picks.get(did, {})}
    with ThreadPoolExecutor(workers) as ex:
        rows = [r for r in ex.map(one, refs) if r]
    write_gz(path, rows)
    _keep("draft", year, pd.DataFrame(rows), DRAFT_COLS)
    return pd.DataFrame(rows)


def drafts(years, refresh_last: bool = False) -> pd.DataFrame:
    d = _years(draft_year, years, refresh_last)
    for c in ("overall", "round", "nfl_team"):     # a draft that hasn't happened has no picks yet
        if c not in d:
            d[c] = None
    for c in ("overall", "round"):
        d[c] = pd.to_numeric(d[c], errors="coerce")
    if "nfl_id" not in d:
        d["nfl_id"] = None
    return d


# ------------------------------------------------------------------ college bios
def _bio(aid: str, refresh: bool = False) -> dict | None:
    path = BIO_DIR / f"{aid}.json.gz"
    if path.exists() and not refresh:
        return read_gz(path)
    try:
        x = get_json(f"{CORE}/college-football/athletes/{aid}", retries=2)
    except Exception:
        return None                      # not cached: tried again next time
    exp = x.get("experience") or {}
    b = {"athlete_id": aid, "name": x.get("displayName"), "pos": (x.get("position") or {}).get("abbreviation"),
         "ht": x.get("height"), "wt": x.get("weight"), "dob": x.get("dateOfBirth"), "exp_years": exp.get("years"),
         "exp": exp.get("abbreviation"), "pro": bool(x.get("proAthlete")),
         "pro_id": _id((x.get("proAthlete") or {}).get("$ref"), "athletes")}
    write_gz(path, b)
    return b


def bios(ids, season: int, active=(), workers: int = 8) -> pd.DataFrame:
    """Bios for these athlete ids: the committed table first, then the cache, then ESPN. ESPN keeps only today's bio, so
    a player ``active`` this season is fetched again when their last one is from an earlier season, and every season's
    is kept (``listed``: the season it was fetched in)."""
    ids = [str(i) for i in pd.unique(pd.Series(list(ids), dtype=str))]
    have = pd.read_parquet(BIOS) if BIOS.exists() else pd.DataFrame(columns=["athlete_id", "listed"])
    latest = have.groupby("athlete_id")["listed"].max().to_dict()
    old = {str(i) for i in active if latest.get(str(i), season) < season}
    todo = [(i, i in old) for i in ids if i not in latest or i in old]
    if todo:
        print(f"  fetching {len(todo)} player bios")
        with ThreadPoolExecutor(workers) as ex:
            new = [b for b in ex.map(lambda t: _bio(*t), todo) if b]
        have = pd.concat([have, pd.DataFrame(new).assign(listed=season)], ignore_index=True).drop_duplicates(["athlete_id", "listed"], keep="last")
        have.to_parquet(BIOS, index=False)
    return have[have["athlete_id"].isin(ids)]


def as_listed(P: pd.DataFrame, B: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Each player-season in P (athlete_id, season) with the bio ESPN had then: the first one fetched from that
    season on, else the last one. Listings start in 2026, so every earlier season gets that one."""
    k = B[["athlete_id", "listed", *cols]].astype({"listed": "int64"}).sort_values("listed")
    q = P[["athlete_id", "season"]].astype({"season": "int64"}).assign(_i=np.arange(len(P))).sort_values("season")
    then = pd.merge_asof(q, k, left_on="season", right_on="listed", by="athlete_id", direction="forward")
    last = q[["athlete_id"]].merge(k.drop_duplicates("athlete_id", keep="last"), on="athlete_id", how="left")
    late = then["listed"].isna()
    out = then[["listed", *cols]].astype(object)
    out[late] = last.loc[late, ["listed", *cols]].astype(object)
    return out.infer_objects().assign(_i=then["_i"]).sort_values("_i").drop(columns="_i").set_axis(P.index)


# ------------------------------------------------------------------ college season defensive stats
STATS_URL = "https://site.web.api.espn.com/apis/common/v3/sports/football/college-football/statistics/byathlete"
DEF_DIR = RAW / "defense"
DEF_COLS = {("defensive", "soloTackles"): "solo", ("defensive", "totalTackles"): "tackles", ("defensive", "sacks"): "sacks",
            ("defensive", "tacklesForLoss"): "tfl", ("defensive", "passesDefended"): "pd",
            ("defensiveinterceptions", "interceptions"): "ints", ("general", "fumblesForced"): "ff"}


def season_defense(season: int, refresh: bool = False) -> pd.DataFrame:
    """Every defender's season totals from ESPN's stats pages (all FBS teams, and the FCS players ESPN lists).
    College box scores carry almost no defensive stats before 2023, so these fill them in."""
    path = DEF_DIR / f"{season}.json.gz"
    if not refresh:
        if path.exists():
            d = pd.DataFrame(read_gz(path))
            if not _hist("defense", season).exists():
                _keep("defense", season, d)
            return d
        if _hist("defense", season).exists():
            return pd.read_parquet(_hist("defense", season))
    rows = []
    for extra in ("", "&conference=81"):                # FBS (the default), then FCS
        page = 1
        while True:
            d = get_json(f"{STATS_URL}?region=us&lang=en&contentorigin=espn&isqualified=false&limit=1000&page={page}"
                         f"&season={season}&seasontype=2&category=defense{extra}")
            names = {c["name"]: c.get("names", []) for c in d.get("categories", [])}
            for a in d.get("athletes", []):
                at = a.get("athlete") or {}
                r = {"season": season, "athlete_id": str(at.get("id")), "name": at.get("displayName"), "team_id": str(at.get("teamId")),
                     "stat_pos": (at.get("position") or {}).get("abbreviation")}
                for c in a.get("categories", []):
                    for k, v in zip(names.get(c.get("name"), []), c.get("totals") or []):
                        col = DEF_COLS.get((c.get("name"), k))
                        if col:
                            try:
                                r[col] = float(str(v).replace(",", ""))
                            except ValueError:
                                r[col] = None
                rows.append(r)
            if page >= (d.get("pagination") or {}).get("pages", 1):
                break
            page += 1
    out = pd.DataFrame(rows).drop_duplicates(["athlete_id"]) if rows else pd.DataFrame()
    write_gz(path, out.to_dict("records"))
    _keep("defense", season, out)
    return out


def defense(seasons, refresh_last: bool = False) -> pd.DataFrame:
    return _years(season_defense, seasons, refresh_last)



# ------------------------------------------------------------------ high-school recruiting classes (draft eligibility)
REC_DIR = RAW / "recruits"
FIRST_CLASS = 2004


def recruit_class(year: int, refresh: bool = False) -> pd.DataFrame:
    """One recruiting class from ESPN: each recruit's name, position and grade, and the recruit's college athlete id where ESPN
    links it (most players since 2016). A player can't be drafted until three years after the recruit's class."""
    path = REC_DIR / f"{year}.json.gz"
    cols = ["class", "athlete_id", "rec_name", "rec_pos", "rec_grade"]
    if not refresh:
        if path.exists():
            d = pd.DataFrame(read_gz(path))
            if not _hist("recruits", year).exists() and len(d):
                _keep("recruits", year, d, cols)
            return d
        if _hist("recruits", year).exists():
            return pd.read_parquet(_hist("recruits", year))
    rows, page = [], 1
    while True:
        d = get_json(f"{CORE}/college-football/recruiting/{year}/athletes?limit=1000&page={page}")
        for x in d.get("items", []):
            a = x.get("athlete") or {}
            rows.append({"class": year, "athlete_id": str(a["alternateId"]) if a.get("alternateId") else None,
                         "rec_name": a.get("displayName"), "rec_pos": (a.get("position") or {}).get("abbreviation"),
                         "rec_grade": x.get("grade")})
        if page >= d.get("pageCount", 1):
            break
        page += 1
    write_gz(path, rows)
    if rows:
        _keep("recruits", year, pd.DataFrame(rows), cols)
    return pd.DataFrame(rows)


def recruits(years, refresh_last: bool = False) -> pd.DataFrame:
    return _years(recruit_class, years, refresh_last)
