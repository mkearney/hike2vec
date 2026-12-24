"""The point-in-time modelling table: one row per game, team A = home (or the first-listed team at a neutral site),
team B = away, with every feature as of the week before the game."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import geo
from .ratings import STATS, week_index

CUR = [f"{s}_{k}" for s in STATS for k in "od"]          # this season so far (adjusted)
PRI = ["p_" + c for c in CUR]                          # last season's final (adjusted)
# from the plays and box scores (ratings.from_plays, grades.py), and college's season Elo (ratings.season_elo)
FORM = ["play", "scoring", "pace", "exp", "elo_season"]
TEAM_FEATS = (CUR + PRI + ["gp", "elo", "kal", "kal_sd"] + FORM
              + ["qb_val", "qb_delta", "qb_new", "rest", "travel", "talent", "roster", "locked"])
CTX = ["home", "playoff", "wk"]


def side_frame(games: pd.DataFrame, snaps: pd.DataFrame, finals: pd.DataFrame, elo_pre: pd.DataFrame,
               kal_pre: pd.DataFrame, qbp: pd.DataFrame, talent: pd.DataFrame | None = None,
               roster: pd.DataFrame | None = None, locks: pd.DataFrame | None = None,
               form: dict[str, pd.DataFrame] | None = None) -> pd.DataFrame:
    """Per-team features for every game (finished or not, as long as its snapshot exists). ``talent``: college
    recruiting talent by season and team (talent.table); zero when not given. ``roster``: NFL healthy roster value by
    game and team (roster.event_values); a team without one gets its season's average. ``locks``: NFL final-week
    games of teams whose playoff seed can't change (playoffs.final_week_locks). ``form``: the FORM ratings by name, each
    with every game's pregame values for the home and away team (event_id, h, a). A team's ``exp`` stays missing until
    it has played this season."""
    g = games.copy()
    g["wk"] = week_index(g)
    rows = []
    for side, opp in (("home", "away"), ("away", "home")):
        rows.append(pd.DataFrame({"event_id": g["event_id"], "season": g["season"], "wk": g["wk"], "date": g["date"],
                                  "team": g[f"{side}_id"], "side": side, "neutral": g["neutral"],
                                  "city": g["city"], "state": g["state"] if "state" in g else None, "home_id": g["home_id"]}))
    s = pd.concat(rows, ignore_index=True)
    s = s.merge(snaps[["season", "wk", "team", "gp"] + CUR], on=["season", "wk", "team"], how="left")
    f = finals[["season", "team"] + CUR].copy()
    f["season"] += 1
    f = f.rename(columns={c: "p_" + c for c in CUR})
    s = s.merge(f, on=["season", "team"], how="left")
    for c in CUR + PRI + ["gp"]:
        s[c] = s[c].fillna(0.0)
    e = elo_pre.melt(id_vars="event_id", value_vars=["elo_h", "elo_a"], var_name="k", value_name="elo")
    e["side"] = e["k"].map({"elo_h": "home", "elo_a": "away"})
    s = s.merge(e[["event_id", "side", "elo"]], on=["event_id", "side"], how="left")
    k1 = kal_pre.melt(id_vars="event_id", value_vars=["kal_h", "kal_a"], var_name="k", value_name="kal")
    k1["side"] = k1["k"].map({"kal_h": "home", "kal_a": "away"})
    k2 = kal_pre.melt(id_vars="event_id", value_vars=["kal_sd_h", "kal_sd_a"], var_name="k", value_name="kal_sd")
    k2["side"] = k2["k"].map({"kal_sd_h": "home", "kal_sd_a": "away"})
    s = s.merge(k1[["event_id", "side", "kal"]], on=["event_id", "side"], how="left")
    s = s.merge(k2[["event_id", "side", "kal_sd"]], on=["event_id", "side"], how="left")
    for c in FORM:
        if form and c in form:
            f1 = form[c].melt(id_vars="event_id", value_vars=["h", "a"], var_name="k", value_name=c)
            f1["side"] = f1["k"].map({"h": "home", "a": "away"})
            s = s.merge(f1[["event_id", "side", c]], on=["event_id", "side"], how="left")
        else:
            s[c] = np.nan
        if c != "exp":
            s[c] = s[c].fillna(0.0)
    s = s.merge(qbp[["event_id", "team", "qb_id", "qb_val", "qb_delta", "qb_new"]], on=["event_id", "team"], how="left")
    # rest days and travel
    s = s.sort_values(["team", "date"])
    dt = pd.to_datetime(s["date"], utc=True)
    prev = dt.groupby(s["team"]).shift(1)
    prev_season = s.groupby("team")["season"].shift(1)
    rest = (dt - prev).dt.total_seconds() / 86400
    s["rest"] = np.where(prev_season == s["season"], np.clip(rest, 3, 15), 15.0)
    loc_v = [geo.venue_loc(h, se, n, c, st) for h, se, n, c, st in zip(s["home_id"], s["season"], s["neutral"], s["city"], s["state"])]
    loc_t = [geo.home_loc(t, se) for t, se in zip(s["team"], s["season"])]
    s["travel"] = [geo.miles(a, b) / 1000 for a, b in zip(loc_t, loc_v)]
    s["elo"] = s["elo"].fillna(1505.0)
    s["kal"] = s["kal"].fillna(0.0)
    s["kal_sd"] = s["kal_sd"].fillna(5.0)
    from .qb import PRIOR
    s["qb_val"] = s["qb_val"].fillna(PRIOR)
    s["qb_delta"] = s["qb_delta"].fillna(0.0)
    s["qb_new"] = s["qb_new"].fillna(1.0)
    if talent is not None and len(talent):
        tal = talent.assign(team=talent["team"].astype(str))[["season", "team", "talent"]]
        s = s.merge(tal, on=["season", "team"], how="left")
    s["talent"] = s["talent"].fillna(0.0) if "talent" in s else 0.0
    if roster is not None and len(roster):
        s = s.merge(roster[["event_id", "team", "roster"]].drop_duplicates(["event_id", "team"]), on=["event_id", "team"], how="left")
        s["roster"] = s["roster"].fillna(s.groupby("season")["roster"].transform("mean")).fillna(0.0)
    else:
        s["roster"] = 0.0
    if locks is not None and len(locks):
        s = s.merge(locks[["event_id", "team", "locked"]].drop_duplicates(["event_id", "team"]), on=["event_id", "team"], how="left")
    s["locked"] = s["locked"].fillna(0.0) if "locked" in s else 0.0
    return s


def game_table(games: pd.DataFrame, sides: pd.DataFrame) -> pd.DataFrame:
    """Join the two sides into one row per game (columns a_* and b_*) plus context and the result."""
    g = games.copy()
    g["wk"] = week_index(g)
    A = sides[sides["side"] == "home"].set_index("event_id")[TEAM_FEATS + ["team", "qb_id"]].add_prefix("a_")
    B = sides[sides["side"] == "away"].set_index("event_id")[TEAM_FEATS + ["team", "qb_id"]].add_prefix("b_")
    t = g.set_index("event_id").join(A, how="inner").join(B, how="inner").reset_index()
    t["home"] = np.where(t["neutral"], 0.0, 1.0)
    t["playoff"] = (t["stype"] == 3).astype(float)
    t["margin"] = t["home_pts"] - t["away_pts"]
    t["total"] = t["home_pts"] + t["away_pts"]
    return t
