"""Player tables: season box-score lines from ESPN, EPA by role from the play-by-play, and career lines.

EPA is credited the way public football analysis usually does it: a dropback (pass, sack or scramble) to the
passer, a designed run to the ball carrier, a target to the receiver (the passer shares that play, so passer and
receiver EPA overlap). Each rate is shrunk toward a typical backup's rate and stated per play above the league
average that season. Impact turns a rate into points per game: (rate - backup rate) x plays per game.

Defensive players and linemen have no play-by-play credit in public data, so they get box-score lines only.

NFL stats come in two parts, the regular season and the postseason, like the league's own records. A few playoff games
say little about a player, so his postseason Value starts from his regular-season one instead of a backup's. In college
every game counts toward one season line, bowls and the playoff included.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .epa import offense_plays

# shrinkage (plays of prior weight) and the prior (a typical backup's EPA per play vs league average)
ROLE = {"db": (250.0, -0.08), "rush": (120.0, -0.04), "tgt": (80.0, -0.06)}
SUM_COLS = ["pass_cmp", "pass_att", "pass_yds", "pass_td", "pass_int", "sacked", "sack_yds", "rush_att", "rush_yds",
            "rush_td", "rec", "targets", "rec_yds", "rec_td", "fum", "fum_lost", "tackles", "solo", "sacks", "tfl",
            "pd", "qb_hits", "def_td", "ints", "int_yds", "int_td", "kr", "kr_yds", "kr_td", "pr", "pr_yds", "pr_td",
            "fgm", "fga", "xpm", "xpa", "kick_pts", "punts", "punt_yds"]


def role_epa(plays: pd.DataFrame, games: set | None = None) -> pd.DataFrame:
    """Per player per season: dropbacks, designed runs and targets with EPA (raw and vs league average). ``games``
    (event ids) counts only those games' plays; the league average is every play's either way."""
    o = offense_plays(plays)
    out = []
    lg = {}
    for role, col, m in (("db", "passer_id", o["kind"] == "pass"),
                         ("rush", "rusher_id", (o["kind"] == "rush")),
                         ("tgt", "target_id", (o["kind"] == "pass") & ~o["sack"] & o["target_id"].notna())):
        d = o[m & o[col].notna()]
        lg[role] = d.groupby("season")["epa"].mean()
        if games is not None:
            d = d[d["event_id"].astype(str).isin(games)]
        a = d.groupby(["season", col, "off"]).agg(n=("epa", "size"), epa=("epa", "sum"), sr=("success", "mean"),
                                                   g=("event_id", "nunique")).reset_index()
        a = a.rename(columns={col: "athlete_id", "off": "team_id"})
        a["role"] = role
        a["epa_rel"] = a["epa"] - a["n"] * a["season"].map(lg[role])
        out.append(a)
    return pd.concat(out, ignore_index=True)


def shrunk(n, epa_rel, role, start=None):
    k, prior = ROLE[role]
    return (epa_rel + k * (prior if start is None else start)) / (n + k)


def value_impact(n, epa_rel, g, role, start=None):
    """Value (EPA per play vs the league average, shrunk toward a typical backup, or toward ``start``) and Impact
    (points per game over that backup) from plays, EPA vs average, and games played. Numbers or Series."""
    val = shrunk(n, epa_rel, role, start)
    return val, (val - ROLE[role][1]) * n / np.maximum(g, 1)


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
