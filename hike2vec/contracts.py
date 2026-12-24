"""Contracts on the Players table (NFL only): what each player is paid, and what his play this season is worth.

The contracts are nflverse's copy of a contract history site's data, the same file roster.py uses. A player's current
contract is the one marked active. Its average per year (APY) is the usual way to compare NFL contracts, since base
salary, bonuses, and cap hits move money between years. Years left counts this season, through the last one that pays
cash. The file lists a first-rounder's fifth-year option only in the season-by-season pay, so that season's pay is it.

The rating asks whether a player is playing up to his contract. Within his position group, his pay ranks him among
everyone paid, and so does his contribution this season: Impact (points per game over a backup, summed over his
roles) times the share of his team's games he played. The score is his contribution percentile minus his pay
percentile, from -100 to +100. Paid like the 5th-best quarterback and playing like the 5th-best is 0, a fair deal.
Players with a starter's contract are always rated; cheaper players once they've had a regular's role (see REGULAR).
Offensive linemen, kickers, and punters have no rating, so they get pay and years only.

Players are matched to ESPN athlete ids through nflverse's player table and this season's weekly rosters.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .defenders import GROUP as DEF_GROUP
from .roster import _file

# position groups that rank players against each other; anything else gets no rating
PRICE_GROUP = {"QB": "QB", "RB": "RB", "FB": "RB", "WR": "WR", "TE": "TE", **DEF_GROUP}
ROLES = ("db", "rush", "tgt", "def")
MIN_GROUP = 15            # a group needs this many rated players to rank them
# Who gets rated: anyone with a starter's contract (top quarter of pay in the group), and anyone else once he's had a
# regular's role. Plays per team game: dropbacks for quarterbacks, runs plus targets for backs, targets for receivers;
# defenders need credited plays in half their team's games. Without this, a backup who threw three passes would
# rank as a bargain.
TOP_PAY_Q = 0.75
REGULAR = {"QB": 15.0, "RB": 6.0, "WR": 2.5, "TE": 2.0}


def _cash(history) -> dict[int, float]:
    """season -> cash paid (millions), from a player's season-by-season pay. The void years on the end pay none."""
    rows = history if history is not None else []
    return {int(h["year"]): float(h["cash_paid"]) for h in rows if str(h.get("year")).isdigit() and (h.get("cash_paid") or 0) > 0}


def current(season: int) -> pd.DataFrame:
    """ESPN athlete id -> cteam (the contract's team: a name, or abbreviations like "CHI/BUF" after a trade), apy
    (millions), yrs (seasons left, counting this one), for every active contract."""
    c = pd.read_parquet(_file("contracts", "historical_contracts.parquet", fresh=True),
                        columns=["gsis_id", "team", "is_active", "year_signed", "years", "apy", "contract_history", "season_history"])
    c = c[c["is_active"].fillna(False) & c["gsis_id"].notna() & c["apy"].notna()]
    rows = []
    for r in c.itertuples():
        ys, yrs = int(r.year_signed), int(r.years or 1)
        act = [h for h in (r.contract_history if r.contract_history is not None else [])
               if h.get("status") == "Active" and h.get("year_signed") == ys]
        kind = str(act[-1].get("contract_type") or "") if act else ""
        end, apy, cash = ys + ("Extension" in kind) + max(yrs, 1) - 1, float(r.apy), _cash(r.season_history)
        if kind == "Drafted" and end < season and season in cash:
            apy = cash[season]                    # the fifth-year option
        # The pay by season knows the real last year: an extension signed two years early starts two years later. A deal
        # signed this month may not be in it yet, so then the years signed for count.
        end = max(cash) if cash and max(cash) >= season else end
        if end >= season:
            rows.append((r.gsis_id, r.team, apy, end - season + 1))
    k = pd.DataFrame(rows, columns=["gsis_id", "cteam", "apy", "yrs"]).drop_duplicates("gsis_id", keep="last")
    ids = espn_ids(season)
    return k.merge(ids, on="gsis_id").drop_duplicates("id", keep="last").set_index("id")[["cteam", "apy", "yrs"]]


def espn_ids(season: int) -> pd.DataFrame:
    """gsis_id, id (ESPN athlete id as a string), from the player table and this season's weekly rosters."""
    frames = []
    try:
        p = pd.read_parquet(_file("players", "players.parquet", fresh=True), columns=["gsis_id", "espn_id"])
        frames.append(p)
    except Exception as e:
        print(f"  contracts: no player table ({e})")
    try:
        w = pd.read_parquet(_file("weekly_rosters", f"roster_weekly_{season}.parquet", fresh=True), columns=["gsis_id", "espn_id"])
        frames.append(w)
    except Exception as e:
        print(f"  contracts: no weekly rosters ({e})")
    if not frames:
        return pd.DataFrame(columns=["gsis_id", "id"])
    m = pd.concat(frames, ignore_index=True).dropna()
    m["id"] = pd.to_numeric(m["espn_id"], errors="coerce").dropna().astype("int64").astype(str)
    return m.dropna(subset=["id"])[["gsis_id", "id"]].drop_duplicates()


def attach(tab: pd.DataFrame, season: int) -> pd.DataFrame:
    """Add apy, yrs (pay per year in millions, seasons left), pay_rk and imp_rk (ranks among the paid players in the
    position group, 1 = best paid or most impact), grp_n (how many), and score (-100 to +100) to the players table
    (one row per player, ``athlete_id``, ``team``, ``pos``, ``g``, and the role impacts). A failed download leaves the
    table as it was."""
    try:
        k = current(season)
    except Exception as e:
        print(f"  contracts skipped: {e!r}")
        return tab
    t = tab.copy()
    aid = t["athlete_id"].astype(str)
    # a contract with another team's name on it (no trade in between) is out of date: the player has moved on
    ct = aid.map(k["cteam"])
    ok = ct.notna() & (ct.str.contains("/", regex=False) | (ct == t["team"]))
    t["apy"] = aid.map(k["apy"]).where(ok)
    t["yrs"] = aid.map(k["yrs"]).where(ok)
    imp = sum(t[f"{r}_imp"].fillna(0.0) for r in ROLES if f"{r}_imp" in t)
    team_g = t.groupby("team")["g"].transform("max").clip(lower=1)
    t["_c"] = imp * t["g"].fillna(0) / team_g
    grp = t["pos"].map(PRICE_GROUP)
    col = lambda c: t[c].fillna(0) if c in t else pd.Series(0.0, index=t.index)
    vol = {"QB": col("db_n"), "RB": col("rush_n") + col("tgt_n"), "WR": col("tgt_n"), "TE": col("tgt_n")}
    per_g = pd.Series(np.nan, index=t.index)
    for g_, v in vol.items():
        m = grp == g_
        per_g[m] = (v / team_g)[m]
    regular = (per_g >= grp.map(REGULAR)) | (grp.isin(["DL", "LB", "DB"]) & (col("def_g") / team_g >= 0.5))
    paid = t["apy"].notna() & grp.notna()
    top = t["apy"] >= t[paid].groupby(grp[paid])["apy"].transform(lambda a: a.quantile(TOP_PAY_Q)).reindex(t.index)
    paid &= regular | top
    for c in ("pay_rk", "imp_rk", "grp_n", "score"):
        t[c] = np.nan
    for _, d in t[paid].groupby(grp[paid]):
        n = len(d)
        if n < MIN_GROUP:
            continue
        t.loc[d.index, "pay_rk"] = d["apy"].rank(ascending=False, method="min")
        t.loc[d.index, "imp_rk"] = d["_c"].rank(ascending=False, method="min")
        t.loc[d.index, "grp_n"] = n
        # percentiles, ties averaged, so a pile of minimum salaries sits at its middle
        t.loc[d.index, "score"] = 100 * (d["_c"].rank(pct=True) - d["apy"].rank(pct=True))
    print(f"  contracts: {int(t['apy'].notna().sum())} paid, {int(t['score'].notna().sum())} rated")
    return t.drop(columns=["_c"])
