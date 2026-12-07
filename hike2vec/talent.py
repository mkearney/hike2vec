"""Recruiting talent (college football only): how much highly graded high-school talent each team signed over its last
four recruiting classes.

ESPN's recruiting list gives every recruit's grade. The school a recruit signed with is only on the recruit's own page,
so this module reads that page for every recruit graded 75 or higher (about 700 to 2,900 a class). Grades have drifted
up over the years, so only each class's top TOP recruits count. A recruit's points are his grade minus the grade of the
class's TOP-th recruit, plus one: in a class where the cutoff is 76, a 90 counts 15. A team's talent for a season is
the sum of its signees' points in that season's class and the three before it. A class signs in February, so the
season it plays in already knows it.

Raw pages are cached under data/cfb/raw/recruits/signed/; the compact table (one row per recruit) is committed in
history/cfb/talent/<class>.parquet so a fresh checkout doesn't refetch them.

research/talent.md has the backtest.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from .config import HIST, RAW
from .http import get_json, read_gz, write_gz

CORE = "https://sports.core.api.espn.com/v2/sports/football/leagues/college-football"
SIGNED_DIR = RAW / "recruits" / "signed"
MIN_GRADE = 75
FIRST_CLASS = 2006            # ESPN's grades start with the 2006 class
TOP = 1200                    # recruits per class that count
YEARS = 4                     # classes that count toward a season: that season's and the three before
SIGNED = {"Signed", "Committed", "Enrolled", "Verbal"}
COLS = ["cls", "rid", "grade", "pos", "team_id", "status"]


def _hist(year: int):
    return HIST / "talent" / f"{year}.parquet"


def _school(rid: str) -> tuple[str | None, str | None]:
    """The team a recruit signed (or committed) with, from the recruit's page."""
    try:
        d = get_json(f"{CORE}/recruits/{rid}")
    except Exception:
        return None, "fail"
    for s in d.get("schools") or []:
        st = (s.get("status") or {}).get("description")
        ref = (s.get("team") or {}).get("$ref", "")
        if st in SIGNED and "/teams/" in ref:
            return ref.split("/teams/")[1].split("?")[0], st
    return None, "none"


def signings(year: int, refresh: bool = False, workers: int = 8) -> pd.DataFrame:
    """Every recruit in one class graded MIN_GRADE or higher, with the team he signed with (team_id None if ESPN has
    none)."""
    if not refresh and _hist(year).exists():
        return pd.read_parquet(_hist(year))
    path = SIGNED_DIR / f"{year}.json.gz"
    if path.exists() and not refresh:
        rows = read_gz(path)
    else:
        rows, page = [], 1
        while True:
            d = get_json(f"{CORE}/recruiting/{year}/athletes?limit=1000&page={page}")
            for x in d.get("items", []):
                if (x.get("grade") or 0) >= MIN_GRADE:
                    rows.append({"cls": year, "rid": x["$ref"].split("/recruits/")[1].split("?")[0], "grade": x["grade"],
                                 "pos": ((x.get("athlete") or {}).get("position") or {}).get("abbreviation")})
            if page >= d.get("pageCount", 1):
                break
            page += 1
        with ThreadPoolExecutor(workers) as ex:
            found = list(ex.map(_school, [r["rid"] for r in rows]))
        for r, (team, st) in zip(rows, found):
            r["team_id"], r["status"] = team, st
        write_gz(path, rows)
    df = pd.DataFrame(rows, columns=COLS)
    if len(df) and (df["status"] != "fail").all():
        _hist(year).parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(_hist(year), index=False)
    return df


def table(seasons, refresh_last: bool = False) -> pd.DataFrame:
    """Talent for every team and season: the sum of points (see the module notes) over the season's class and the three
    before it. Seasons whose window starts before FIRST_CLASS are scaled up to four classes."""
    first = max(FIRST_CLASS, min(seasons) - YEARS + 1)
    last = max(seasons)
    C = pd.concat([signings(y, refresh=refresh_last and y == last) for y in range(first, last + 1)], ignore_index=True)
    C = C[C["team_id"].notna()].copy()
    rank = C.groupby("cls")["grade"].rank(ascending=False, method="first")
    cut = C[rank <= TOP].groupby("cls")["grade"].min()
    C["pts"] = np.clip(C["grade"] - C["cls"].map(cut) + 1, 0, None)
    per = C.groupby(["cls", "team_id"])["pts"].sum()
    rows = []
    for s in seasons:
        cls = [c for c in range(s - YEARS + 1, s + 1) if c >= FIRST_CLASS]
        if not cls:
            continue
        v = per[per.index.get_level_values(0).isin(cls)].groupby(level=1).sum() * YEARS / len(cls)
        rows.append(pd.DataFrame({"season": s, "team": v.index.astype(str), "talent": v.to_numpy(float)}))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=["season", "team", "talent"])


def lin_cols(t: pd.DataFrame) -> list[np.ndarray]:
    """The college linear model's talent inputs, home minus away in hundreds of talent points: the difference itself,
    and the difference divided by the week (talent says the most before a team has played)."""
    d = (t["a_talent"] - t["b_talent"]).to_numpy(float) / 100
    wk = np.clip(t["wk"].to_numpy(float), 1, None)
    return [d, d / wk]
