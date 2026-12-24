"""Player tables: season box-score lines from ESPN, EPA by role from the play-by-play, and career lines.

EPA is credited the way public football analysis usually does it: a dropback (pass, sack or scramble) to the
passer, a designed run to the ball carrier, a target to the receiver (the passer shares that play, so passer and
receiver EPA overlap). Value is EPA per play against what an average offense gets from the same defenses that season,
and in college an average offense at the same level (FBS or FCS). Small samples are shrunk toward a little below
average. Impact turns Value into points per game: (Value - a typical backup's) x plays per game.

Defensive players and linemen have no play-by-play credit in public data, so they get box-score lines only.

NFL stats come in two parts, the regular season and the postseason, like the league's own records. A few playoff games
say little about a player, so his postseason Value starts from his regular-season one instead of a backup's. In college
every game counts toward one season line, bowls and the playoff included.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import COLLEGE
from .epa import offense_plays

# Shrinkage: plays of prior weight, and what a small sample is shrunk toward (EPA per play against average). They're
# the numbers that best predict a player's other games of the same season, over every season since 2009
# (research/prospect_audit/values.py). Picked on earlier seasons only, they beat the old hand-set ones in later ones.
ROLES = {"nfl": {"db": (140.0, -0.06), "rush": (140.0, 0.0), "tgt": (100.0, -0.03)},
         "cfb": {"db": (100.0, -0.06), "rush": (80.0, -0.01), "tgt": (60.0, -0.03)}}
ROLE = ROLES["cfb" if COLLEGE else "nfl"]
# What backups have averaged since 2009, the same in both leagues: passers behind a team's main one, runners outside its
# top two, and receivers outside its top four.
BACKUP = {"db": -0.135, "rush": 0.0, "tgt": -0.09}
# College play text left the receiver off about a quarter of incompletions through 2020, and 38 to 68 percent of them from
# 2021 to 2024. Since 2025 it's 6 or 7 percent, which we take to be throwaways. Before then, the rest are shared out
# (``_unnamed``). It never names one on an interception, so those count for nobody.
TARGETS_NAMED, THROWAWAYS = 2025, 0.065
SUM_COLS = ["pass_cmp", "pass_att", "pass_yds", "pass_td", "pass_int", "sacked", "sack_yds", "rush_att", "rush_yds",
            "rush_td", "rec", "targets", "rec_yds", "rec_td", "fum", "fum_lost", "tackles", "solo", "sacks", "tfl",
            "pd", "qb_hits", "def_td", "ints", "int_yds", "int_td", "kr", "kr_yds", "kr_td", "pr", "pr_yds", "pr_td",
            "fgm", "fga", "xpm", "xpa", "kick_pts", "punts", "punt_yds"]


def _unnamed(o: pd.DataFrame) -> pd.DataFrame:
    """College incompletions before 2025 whose text names no receiver, shared out among the receivers named in that game
    by their share of its named targets: rows with a fraction of a play each (``n``) and the unnamed ones' average EPA.
    Without this, a receiver whose home scorer never names an incompletion gets credit for their catches alone."""
    p = o[(o["kind"] == "pass") & ~o["sack"].astype(bool) & (o["season"] < TARGETS_NAMED)]
    if p.empty:
        return p
    named = p["target_id"].notna()
    inc = p[~p["complete"].astype(bool) & ~p["interception"].astype(bool)]
    k = ["event_id", "off"]
    lost = inc[inc["target_id"].isna()]
    m = pd.DataFrame({"all": inc.groupby(k).size(), "lost": lost.groupby(k).size(), "epa": lost.groupby(k)["epa"].mean(),
                      "x": lost.groupby(k)["x"].mean()}).dropna()
    m["extra"] = (m["lost"] - THROWAWAYS * m["all"]).clip(lower=0)
    t = p[named].groupby(["season", "event_id", "off", "def", "target_id"]).size().rename("n").reset_index()
    t = t.merge(m.loc[m["extra"] > 0, ["extra", "epa", "x"]].reset_index(), on=k)
    t["n"] = t["extra"] * t["n"] / t.groupby(k)["n"].transform("sum")
    return t.drop(columns="extra")


def role_epa(plays: pd.DataFrame, games: set | None = None, defense: pd.DataFrame | None = None, members: dict | None = None) -> pd.DataFrame:
    """Per player per season: dropbacks, designed runs and targets with EPA, raw and against average (``epa_rel``).
    ``games`` (event ids) counts only those games' plays; the average is every play's either way. ``defense`` (the
    adjusted ratings: season, team, pass_d, rush_d) takes what each defense usually allows out of each play, so nobody gains
    from an easy schedule. ``members`` (season -> team -> level, college only) keeps separate averages for the FBS
    and the FCS."""
    o = offense_plays(plays)
    level = {(s, str(t)): v["level"] for s, m in (members or {}).items() for t, v in m.items()}
    out = []
    for role, col, m, rating in (("db", "passer_id", o["kind"] == "pass", "pass_d"),
                                 ("rush", "rusher_id", o["kind"] == "rush", "rush_d"),
                                 ("tgt", "target_id", (o["kind"] == "pass") & ~o["sack"].astype(bool), "pass_d")):
        d = o[m].assign(n=1.0)
        d["x"] = d["epa"]
        if defense is not None and len(defense):
            r = defense.assign(team=defense["team"].astype(str)).set_index(["season", "team"])[rating]
            d["x"] -= r.reindex(pd.MultiIndex.from_arrays([d["season"], d["def"].astype(str)])).fillna(0.0).to_numpy()
        lost = _unnamed(d) if role == "tgt" and COLLEGE else None
        d = d[d[col].notna()]
        if lost is not None and len(lost):
            d = pd.concat([d, lost.assign(success=np.nan)], ignore_index=True)
        d = d.assign(_epa=d["n"] * d["epa"], _x=d["n"] * d["x"], level=[level.get(k, "") for k in zip(d["season"], d["off"].astype(str))])
        lg = d.groupby(["season", "level"])[["_x", "n"]].transform("sum")
        d["_x"] -= d["n"] * lg["_x"] / lg["n"]
        if games is not None:
            d = d[d["event_id"].astype(str).isin(games)]
        a = d.groupby(["season", col, "off"]).agg(n=("n", "sum"), epa=("_epa", "sum"), sr=("success", "mean"),
                                                   g=("event_id", "nunique"), epa_rel=("_x", "sum")).reset_index()
        a = a.rename(columns={col: "athlete_id", "off": "team_id"})
        a["role"] = role
        out.append(a)
    return pd.concat(out, ignore_index=True)


def shrunk(n, epa_rel, role, start=None):
    k, prior = ROLE[role]
    return (epa_rel + k * (prior if start is None else start)) / (n + k)


def value_impact(n, epa_rel, g, role, start=None):
    """Value (EPA per play against average, shrunk toward ``ROLE``'s prior, or toward ``start``) and Impact (points per
    game over a typical backup) from plays, EPA against average, and games played. Numbers or Series."""
    val = shrunk(n, epa_rel, role, start)
    return val, (val - BACKUP[role]) * n / np.maximum(g, 1)


def season_values(rep: pd.DataFrame) -> pd.Series:
    """(role, season, athlete_id) -> the season's Value, over every team he played for."""
    a = rep.groupby(["role", "season", "athlete_id"])[["n", "epa_rel"]].sum()
    return pd.concat([shrunk(d["n"], d["epa_rel"], role) for role, d in a.groupby(level=0)]) if len(a) else pd.Series(dtype=float)


def season_table(box: pd.DataFrame, rep: pd.DataFrame, season: int, start: pd.Series | None = None) -> pd.DataFrame:
    """One row per player for a season (team = the team the player played for most recently). ``start``
    (``season_values``) is what each Value is shrunk toward, where it has one."""
    b = box[box["season"] == season].copy()
    for c in SUM_COLS:
        if c not in b:
            b[c] = np.nan
    b = b.sort_values("event_id")
    last_team = b.groupby("athlete_id")["team_id"].last()
    name = b.groupby("athlete_id")["name"].last()
    tot = b.groupby("athlete_id")[SUM_COLS].sum(min_count=1)
    tot["g"] = b.groupby("athlete_id")["event_id"].nunique()
    tot["team_id"] = last_team
    tot["name"] = name
    r = rep[rep["season"] == season].groupby(["athlete_id", "role"])[["n", "epa", "epa_rel", "g"]].sum().unstack("role")
    for role in ("db", "rush", "tgt"):
        n = r[("n", role)] if ("n", role) in r else pd.Series(dtype=float)
        e = r[("epa_rel", role)] if ("epa_rel", role) in r else pd.Series(dtype=float)
        raw = r[("epa", role)] if ("epa", role) in r else pd.Series(dtype=float)
        tot[f"{role}_n"] = n.reindex(tot.index).fillna(0)
        tot[f"{role}_epa"] = raw.reindex(tot.index)
        at = None
        if start is not None:
            at = start.reindex(pd.MultiIndex.from_product([[role], [season], tot.index])).fillna(ROLE[role][1]).to_numpy()
        tot[f"{role}_val"], tot[f"{role}_imp"] = value_impact(tot[f"{role}_n"], e.reindex(tot.index).fillna(0), tot["g"], role, at)
    tot = tot.reset_index()
    return tot


def career_table(box: pd.DataFrame, rep: pd.DataFrame) -> pd.DataFrame:
    """One row per player per season per team, all seasons: box-score totals and EPA by role."""
    b = box.copy()
    for c in SUM_COLS:
        if c not in b:
            b[c] = np.nan
    tot = b.groupby(["athlete_id", "season", "team_id"])[SUM_COLS].sum(min_count=1)
    tot["g"] = b.groupby(["athlete_id", "season", "team_id"])["event_id"].nunique()
    r = rep.groupby(["athlete_id", "season", "team_id", "role"])[["n", "epa", "epa_rel"]].sum().unstack("role")
    r.columns = [f"{role}_{c}" for c, role in r.columns]
    tot = tot.join(r, how="left").reset_index()
    return tot
