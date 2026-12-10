"""Contracts on the Players table (NFL only): what each player is paid, and what his play this season is worth.

The contracts are nflverse's copy of a contract history site's data, the same file roster.py uses. A player's current
contract is the one marked active. Its average per year (APY) is the usual way to compare NFL contracts, since base
salary, bonuses, and cap hits move money between years. Years left counts this season. An extension starts the season
after it's signed and runs for the years it adds, as in roster.py.

Worth prices this season's play at each position's going rate. Contribution is the player's Impact (points per game
over a backup, summed over his roles) times the share of his team's games he played. Within a position group, every
player is paid at least a floor (about a minimum salary), and the group's pay above the floor is split in proportion
to contribution. So a group's total worth equals its total pay, and surplus (worth minus pay) ranks contracts against
others at the same position: a quarterback is compared with quarterbacks, not with safeties. Offensive linemen,
kickers, and punters have no rating, so they get pay and years but no worth.

Players are matched to ESPN athlete ids through nflverse's player table and this season's weekly rosters.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .defenders import GROUP as DEF_GROUP
from .roster import _file

# position groups that set their own price; anything else gets no worth
PRICE_GROUP = {"QB": "QB", "RB": "RB", "FB": "RB", "WR": "WR", "TE": "TE", **DEF_GROUP}
ROLES = ("db", "rush", "tgt", "def")
FLOOR_Q = 0.10            # the floor is this quantile of APY in the priced pool (about a minimum salary)
MIN_GROUP = 15            # a group needs this many paid players to set a price


def current(season: int) -> pd.DataFrame:
    """ESPN athlete id -> cteam (the contract's team: a name, or abbreviations like "CHI/BUF" after a trade), apy
    (millions), yrs (seasons left, counting this one), for every active contract."""
    c = pd.read_parquet(_file("contracts", "historical_contracts.parquet", fresh=True),
                        columns=["gsis_id", "team", "is_active", "year_signed", "years", "apy", "contract_history"])
    c = c[c["is_active"].fillna(False) & c["gsis_id"].notna() & c["apy"].notna()]
    rows = []
    for r in c.itertuples():
        ys, yrs = int(r.year_signed), int(r.years or 1)
        act = [h for h in (r.contract_history if r.contract_history is not None else [])
               if h.get("status") == "Active" and h.get("year_signed") == ys]
        ext = bool(act) and "Extension" in str(act[-1].get("contract_type") or "")
        end = ys + ext + max(yrs, 1) - 1
        if end >= season:
            rows.append((r.gsis_id, r.team, float(r.apy), end - season + 1))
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
    """Add apy, yrs, worth, and surplus (millions per year) to the players table (one row per player, ``athlete_id``,
    ``team``, ``pos``, ``g``, and the role impacts). A failed download leaves the table as it was."""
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
    t["_c"] = (imp * t["g"].fillna(0) / team_g).clip(lower=0.0)
    t["_grp"] = t["pos"].map(PRICE_GROUP)
    paid = t["apy"].notna() & t["_grp"].notna()
    floor = float(t.loc[paid, "apy"].quantile(FLOOR_Q)) if paid.any() else 0.0
    t["worth"] = np.nan
    for grp, d in t[paid].groupby("_grp"):
        if len(d) < MIN_GROUP or d["_c"].sum() <= 0:
            continue
        rate = max(d["apy"].sum() - floor * len(d), 0.0) / d["_c"].sum()
        t.loc[d.index, "worth"] = floor + rate * d["_c"]
    t["surplus"] = t["worth"] - t["apy"]
    n = int(t["worth"].notna().sum())
    print(f"  contracts: {int(t['apy'].notna().sum())} paid, {n} priced (floor {floor:.2f}M)")
    return t.drop(columns=["_c", "_grp"])
