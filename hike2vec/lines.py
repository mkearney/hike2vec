"""Corrected closing spreads for seasons where ESPN's pickcenter line isn't the close, and every game's opening and
closing total (benchmarks and the edge layer only, never a game-model input).

The pickcenter's "consensus" line isn't always the close. In 2014-2016 it matches ESPN's "Opening" entry in 59-100
percent of NFL games and 82-99 percent of college games, while the sportsbooks listed beside it sit about 1.4 points
away. Later seasons sometimes name the wrong favorite (a few games a season). For 2014-2023, lines_close.parquet
holds the median closing spread across the sportsbooks in ESPN's odds list (research/fetch_odds.py downloads it;
build_close() writes the file), and pipeline.store_lines puts it in place of the pickcenter line. A game gets no line
in those seasons when its odds list has no sportsbook, or when the books and a rating site name opposite favorites
by 2 or more points (a garbled entry).

totals.parquet holds each game's opening and closing total, the median across the sportsbooks in ESPN's odds list,
plus the over and under prices at the close. ESPN keeps an opening total only some years: 2014-2016 list a separate
"Opening" entry, and from 2023 each book carries its own open and close. Other years have no opener, so they're left
out. The edge layer (edge.py) uses it to fit the market-aware total.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .config import HIST, RAW

CLOSE = HIST / "lines_close.parquet"
TOTALS = HIST / "totals.parquet"
TOTAL_COLS = ["season", "event_id", "total_open", "total_close", "over_price", "under_price"]
NOT_TOTAL_BOOKS = ("live", "consensus", "numberfire", "teamrankings", "accuscore")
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


def _num(x) -> float:
    try:
        return float(str(x).replace("+", ""))
    except (TypeError, ValueError):
        return float("nan")


def book_totals(odds: dict) -> dict:
    """Median opening and closing total across the sportsbooks in one ESPN odds list, and the median over and under
    prices at the close (American odds). NaN where no book has the number. A list with an "Opening" entry (2014-2016)
    takes its total as the open and the books' totals as the close."""
    opens, closes, overs, unders, opening = [], [], [], [], float("nan")
    for it in odds.get("items") or []:
        name = ((it.get("provider") or {}).get("name") or "").lower()
        if any(k in name for k in NOT_TOTAL_BOOKS):
            continue
        if name == "opening":
            opening = _num(it.get("overUnder"))
            continue
        o, c = it.get("open") or {}, it.get("close") or {}
        opens.append(_num((o.get("total") or {}).get("american")))
        cl = _num((c.get("total") or {}).get("american"))
        closes.append(cl if cl == cl else _num(it.get("overUnder")))
        overs.append(_num((c.get("over") or {}).get("american")))
        unders.append(_num((c.get("under") or {}).get("american")))

    def med(v):
        v = [x for x in v if x == x and x > 20]   # a total under 20 is a garbled entry
        return float(np.median(v)) if v else float("nan")

    def med_price(v):
        v = [x for x in v if x == x]
        return float(np.median(v)) if v else float("nan")
    op = opening if opening == opening and opening > 20 else med(opens)
    return {"total_open": op, "total_close": med(closes), "over_price": med_price(overs), "under_price": med_price(unders)}


def build_totals(seasons) -> pd.DataFrame:
    """Write totals.parquet from the odds lists in data/<league>/raw/espn/odds/<season>/<event>.json, keeping the
    rows already stored for seasons not rebuilt. Only games with both an open and a close are kept."""
    rows = []
    for s in seasons:
        for f in sorted((RAW / "espn" / "odds" / str(s)).glob("*.json")):
            rows.append({"season": s, "event_id": f.stem, **book_totals(json.loads(f.read_text() or "{}"))})
    new = pd.DataFrame(rows, columns=TOTAL_COLS)
    new = new[new["total_open"].notna() & new["total_close"].notna()]
    old = pd.read_parquet(TOTALS) if TOTALS.exists() else pd.DataFrame(columns=TOTAL_COLS)
    out = pd.concat([old[~old["season"].isin(list(seasons))], new], ignore_index=True)
    out = out.assign(event_id=out["event_id"].astype(str), season=out["season"].astype(int))
    out = out.drop_duplicates("event_id", keep="last").sort_values(["season", "event_id"]).reset_index(drop=True)
    out.to_parquet(TOTALS, index=False)
    return out


def odds_url(event_id: str) -> str:
    from .config import ESPN_SLUG
    return (f"https://sports.core.api.espn.com/v2/sports/football/leagues/{ESPN_SLUG}/events/{event_id}"
            f"/competitions/{event_id}/odds?limit=100")


def update_totals(games: pd.DataFrame, season: int) -> int:
    """Fetch the odds list of every finished game of ``season`` that isn't on disk yet (games that ended in the last
    day are fetched again, in case the close was still settling), then rebuild that season's rows of totals.parquet.
    Returns how many lists were fetched."""
    from .http import get_json
    d = RAW / "espn" / "odds" / str(season)
    d.mkdir(parents=True, exist_ok=True)
    g = games[(games["season"] == season) & games["home_pts"].notna()]
    recent = pd.to_datetime(g["date"], utc=True, errors="coerce") > pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=1)
    n = 0
    for e, new in zip(g["event_id"].astype(str), recent):
        f = d / f"{e}.json"
        if f.exists() and not new:
            continue
        try:
            f.write_text(json.dumps(get_json(odds_url(e))))
            n += 1
        except Exception as ex:   # a missing list just leaves the game out
            print(f"  odds {e}: {ex!r}")
    build_totals([season])
    return n
