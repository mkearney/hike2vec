"""Healthy roster value (NFL only): how much of the salary cap a team has committed to the non-quarterbacks who can
play this week.

A contract's average per year, as a share of that year's salary cap, is a team's own price on a player. For every
team and week this sums the top TOP shares among the active roster's non-quarterbacks, then subtracts the shares of
players listed Out or Doubtful on that week's injury report. Quarterbacks have their own model (qb.py).

The data are nflverse's weekly rosters, injury reports, and schedules, and its copy of a contract history site's
contracts. The contracts carry the year signed but no date. So a contract counts from the season it was signed in,
except for extensions signed that same year: teams extend players who are playing well, often during the season, and
counting those early leaked results into the backtest. An extension counts from the next season, for the number of
years it adds (an extension signed in 2020 for 2 years covers 2021 and 2022). In the season it's signed, the contract
before it counts, though the file often ends that one a year early.

Season files are cached under data/nfl/raw/nflverse/ (the current season and the contracts are refreshed daily);
the team-week table for finished seasons is committed as history/nfl/roster_value.parquet. research/roster.md has
the backtest.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from .config import HIST, RAW, current_season
from .http import get

REL = "https://github.com/nflverse/nflverse-data/releases/download"
DIR = RAW / "nflverse"
HIST_FILE = HIST / "roster_value.parquet"
FIRST = 2016                  # earlier weekly rosters list only game-day actives (see ROSTER)
# The 53-man roster. From 2019 the files split game-day actives (ACT) from inactives (INA), which are named 90
# minutes before kickoff, after a forecast goes out; before 2016 inactives aren't there at all.
ROSTER = ("ACT", "INA")
MAX_LISTED = 60               # 2016's first two weekly files list everyone since the summer, up to 94 names a team
TOP = 30
MIN_SHARE = 0.004             # a player with no contract on file: about a minimum salary
OUT = ("Out", "Doubtful")
# weekly rosters before 2016 use the league's own codes for five teams
ABBR = {"ARZ": "ARI", "BLT": "BAL", "CLV": "CLE", "HST": "HOU", "SL": "STL"}
MAX_AGE = 20 * 3600           # refresh current-season files and contracts after this many seconds
# salary cap by league year, millions
CAP = {2006: 102.0, 2007: 109.0, 2008: 116.0, 2009: 123.0, 2010: 123.0, 2011: 120.4, 2012: 120.6, 2013: 123.0,
       2014: 133.0, 2015: 143.28, 2016: 155.27, 2017: 167.0, 2018: 177.2, 2019: 188.2, 2020: 198.2, 2021: 182.5,
       2022: 208.2, 2023: 224.8, 2024: 255.4, 2025: 279.2, 2026: 301.2}


def _file(tag: str, name: str, fresh: bool) -> str:
    """A release file, cached on disk. ``fresh``: refetch when older than MAX_AGE (a failed refetch keeps the old copy)."""
    path = DIR / name
    if path.exists() and (not fresh or time.time() - path.stat().st_mtime < MAX_AGE):
        return str(path)
    try:
        r = get(f"{REL}/{tag}/{name}", timeout=120)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(r.content)
        tmp.replace(path)
    except Exception as e:
        if not path.exists():
            raise
        print(f"  WARNING: refresh failed for {name} ({e}); using cached copy")
    return str(path)


def shares() -> pd.DataFrame:
    """Each player's contract share of the cap for each season it covers (gsis_id, season, share)."""
    c = pd.read_parquet(_file("contracts", "historical_contracts.parquet", fresh=True), columns=["gsis_id", "contract_history"])
    rows = []
    for gid, hist in zip(c["gsis_id"], c["contract_history"]):
        if not isinstance(gid, str) or hist is None:
            continue
        for h in hist:
            ys, yrs, apy = h.get("year_signed"), h.get("yrs"), h.get("apy")
            if ys is None or yrs is None or apy is None or np.isnan(ys) or np.isnan(apy):
                continue
            ys = int(ys)
            ext = "Extension" in str(h.get("contract_type") or "")
            for s in range(ys + ext, ys + ext + max(int(yrs), 1)):
                rows.append((gid, s, ys, apy / CAP.get(ys, CAP.get(s, 200.0))))
    p = pd.DataFrame(rows, columns=["gsis_id", "season", "ys", "share"])
    p = p.sort_values("ys").groupby(["gsis_id", "season"])["share"].last().reset_index()
    # The file ends a contract the year before its extension is signed, and it has no fifth-year options. So a contract
    # also covers the season after it ends, when no other one does. That's about 15 players a season, some of them stars.
    return pd.concat([p, p.assign(season=p["season"] + 1)], ignore_index=True).drop_duplicates(["gsis_id", "season"])


def season_values(season: int, sh: pd.DataFrame) -> pd.DataFrame:
    """Healthy roster value for every team and week of one season (season, week, abbr, roster)."""
    fresh = season >= current_season()
    R = pd.read_parquet(_file("weekly_rosters", f"roster_weekly_{season}.parquet", fresh),
                        columns=["season", "team", "week", "status", "gsis_id", "position"])
    R["team"] = R["team"].replace(ABBR)
    R = R[R["status"].isin(ROSTER)]
    R = R[(R.groupby(["team", "week"])["gsis_id"].transform("size") <= MAX_LISTED) & (R["position"] != "QB")]
    R = R.merge(sh, on=["gsis_id", "season"], how="left")
    R["share"] = R["share"].fillna(MIN_SHARE)
    R = R.sort_values("share", ascending=False)
    v = R.groupby(["team", "week"]).head(TOP).groupby(["team", "week"])["share"].sum().rename("roster")
    try:
        inj = pd.read_parquet(_file("injuries", f"injuries_{season}.parquet", fresh),
                              columns=["team", "week", "gsis_id", "position", "report_status"])
        inj["team"] = inj["team"].replace(ABBR)
        inj = inj[inj["report_status"].isin(OUT) & (inj["position"] != "QB")].drop_duplicates(["team", "week", "gsis_id"])
        inj = inj.assign(season=season).merge(sh, on=["gsis_id", "season"], how="left")
        out = inj.assign(share=inj["share"].fillna(MIN_SHARE)).groupby(["team", "week"])["share"].sum()
        v = v.sub(out, fill_value=0.0).reindex(v.index).rename("roster")
    except Exception as e:  # no injury file yet (preseason)
        print(f"  roster value {season}: no injury report ({e})")
    return v.reset_index().rename(columns={"team": "abbr"}).assign(season=season)


def team_weeks(seasons) -> pd.DataFrame:
    """season, week, abbr, roster for every season: finished seasons from the committed table when it has them."""
    old = pd.read_parquet(HIST_FILE) if HIST_FILE.exists() else pd.DataFrame(columns=["season", "week", "abbr", "roster"])
    S_now = current_season()
    need = [s for s in seasons if s >= FIRST and (s >= S_now or s not in set(old["season"]))]
    sh = shares() if need else None
    new = [season_values(s, sh) for s in need]
    allv = pd.concat([old[~old["season"].isin(need)]] + new, ignore_index=True)
    allv = allv.astype({"season": int, "week": int, "abbr": str, "roster": float})
    done = allv[allv["season"] < S_now]
    if len(done) and (not HIST_FILE.exists() or len(done) != len(old[old["season"] < S_now])):
        done.sort_values(["season", "week", "abbr"]).to_parquet(HIST_FILE, index=False)
    return allv[allv["season"].isin(list(seasons))]


def event_values(games: pd.DataFrame, seasons) -> pd.DataFrame:
    """event_id, team (ESPN id), roster for every game in ``games`` (finished or upcoming), joined through nflverse's
    schedule. A week with no roster yet (games more than a week out) uses the team's latest week that season."""
    tw = team_weeks(seasons)
    sched = pd.read_csv(_file("schedules", "games.csv", fresh=True),
                        usecols=["season", "week", "espn", "home_team", "away_team"])
    sched = sched[sched["espn"].notna()]
    sched["event_id"] = sched["espn"].astype("int64").astype(str)
    g = games[["event_id", "home_id", "away_id"]].merge(sched, on="event_id", how="inner")
    long = pd.concat([g[["event_id", "season", "week", "home_id", "home_team"]].set_axis(["event_id", "season", "week", "team", "abbr"], axis=1),
                      g[["event_id", "season", "week", "away_id", "away_team"]].set_axis(["event_id", "season", "week", "team", "abbr"], axis=1)],
                     ignore_index=True)
    tw = tw.sort_values("week")
    out = pd.merge_asof(long.sort_values("week"), tw.rename(columns={"week": "rweek"}), left_on="week", right_on="rweek",
                        by=["season", "abbr"], direction="backward")
    return out[["event_id", "team", "roster"]]


PRACTICE = {"Full": "full", "Limited": "limited", "Did Not": "none"}      # how the practice reports start


def practice(up: pd.DataFrame, season: int) -> dict[str, str]:
    """ESPN athlete id -> full, limited, or none: the last practice before each team's next game, for quarterbacks its injury
    report lists as Questionable. ``up``: upcoming games. Empty when the reports can't be read, so the overall odds
    are used."""
    try:
        from .contracts import espn_ids
        sched = pd.read_csv(_file("schedules", "games.csv", fresh=True), usecols=["season", "week", "espn", "home_team", "away_team"])
        sched = sched[(sched["season"] == season) & sched["espn"].notna()]
        sched["event_id"] = sched["espn"].astype("int64").astype(str)
        g = up[["event_id", "date"]].assign(date=pd.to_datetime(up["date"], utc=True)).merge(sched, on="event_id")
        g = pd.concat([g[["date", "week", c]].set_axis(["date", "week", "team"], axis=1) for c in ("home_team", "away_team")])
        g = g.sort_values("date").drop_duplicates("team")
        r = pd.read_parquet(_file("injuries", f"injuries_{season}.parquet", fresh=True),
                            columns=["team", "week", "gsis_id", "position", "report_status", "practice_status"])
        r["team"] = r["team"].replace(ABBR)
        r = r[(r["position"] == "QB") & (r["report_status"] == "Questionable")].astype({"week": int})
        r = r.merge(g.astype({"week": int}), on=["team", "week"]).merge(espn_ids(season), on="gsis_id")
        r["how"] = r["practice_status"].fillna("").str.extract(rf"^({'|'.join(PRACTICE)})", expand=False).map(PRACTICE)
        return r.dropna(subset=["how"]).set_index("id")["how"].to_dict()
    except Exception as e:      # no report this week, or a failed download
        print(f"  practice reports skipped ({e!r})")
        return {}


def latest(games: pd.DataFrame, season: int) -> dict:
    """Each team's (ESPN id) most recent roster value this season, for made-up games (power, playoff odds)."""
    ev = event_values(games[games["season"] == season], [season])
    g = games[["event_id", "date"]].merge(ev, on="event_id")
    g = g[g["roster"].notna()].sort_values("date")
    return g.groupby("team")["roster"].last().to_dict()
