"""Corrected closing spreads for seasons where ESPN's pickcenter line isn't the close (benchmark only, never an input).

The pickcenter's "consensus" line isn't always the close. In 2014-2016 it matches ESPN's "Opening" entry in 59-100
percent of NFL games and 82-99 percent of college games, while the sportsbooks listed beside it sit about 1.4 points
away. Later seasons sometimes name the wrong favorite (a few games a season). For 2014-2023, lines_close.parquet
holds the median closing spread across the sportsbooks in ESPN's odds list (research/fetch_odds.py downloads it;
build_close() writes the file), and pipeline.store_lines puts it in place of the pickcenter line. A game gets no line
in those seasons when its odds list has no sportsbook, or when the books and a rating site name opposite favorites
by 2 or more points (a garbled entry).
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .config import HIST, RAW

CLOSE = HIST / "lines_close.parquet"
CLOSE_SEASONS = range(2014, 2024)
NOT_BOOKS = ("live", "consensus", "numberfire", "teamrankings", "accuscore", "opening")  # entries that aren't a book's close


def book_close(odds: dict) -> float | None:
    """Median home spread across the sportsbooks in one ESPN odds list (negative = home favored). None when no book
    is listed, or when the books and teamrankings name opposite favorites by 2+ points."""
    vals, check = [], None
    for it in odds.get("items") or []:
        name = ((it.get("provider") or {}).get("name") or "").lower()
        try:
            sp = float(it["spread"])
        except (KeyError, TypeError, ValueError):
            continue
        if name == "teamrankings":
            check = sp
        if not any(k in name for k in NOT_BOOKS):
            vals.append(sp)
    if not vals:
        return None
    med = float(np.median(vals))
    if check is not None and abs(med) >= 2 and abs(check) >= 2 and np.sign(med) != np.sign(check):
        return None
    return med


def apply_close(lines: pd.DataFrame, close: pd.DataFrame | None = None) -> pd.DataFrame:
    """Put the sportsbooks' closing spread in place of the pickcenter line for every game in lines_close.parquet
    (a missing value there means the game gets no line)."""
    if close is None:
        close = pd.read_parquet(CLOSE) if CLOSE.exists() else None
    if close is None or close.empty or lines.empty:
        return lines
    fix = dict(zip(close["event_id"].astype(str), close["home_line"].astype(float)))
    out = lines.copy()
    ev = out["event_id"].astype(str)
    has = ev.isin(fix.keys())
    out.loc[has, "home_line"] = ev[has].map(fix).astype(float)
    # games the pickcenter never priced (most of 2023, a few hundred college games a season) get the close too
    seen = set(ev)
    miss = [(e, v) for e, v in fix.items() if v == v and e not in seen]
    if miss:
        add = pd.DataFrame({"event_id": [e for e, _ in miss], "home_line": [v for _, v in miss], "line_provider": "books"})
        out = pd.concat([out, add.reindex(columns=out.columns)], ignore_index=True)
    return out


def build_close(seasons=CLOSE_SEASONS) -> pd.DataFrame:
    """Write lines_close.parquet from the odds lists in data/<league>/raw/espn/odds/<season>/<event>.json (every game
    with a list gets a row; NaN where there's no usable sportsbook line)."""
    rows = []
    for s in seasons:
        for f in sorted((RAW / "espn" / "odds" / str(s)).glob("*.json")):
            v = book_close(json.loads(f.read_text() or "{}"))
            rows.append({"season": s, "event_id": f.stem, "home_line": np.nan if v is None else v})
    out = pd.DataFrame(rows, columns=["season", "event_id", "home_line"])
    out.to_parquet(CLOSE, index=False)
    return out
