"""What the plays say about a team beyond the score, all from the play-by-play and the box scores.

* Play grade: one number per game, on the margin's scale. It averages four things, each the home team's rate minus the
  away team's: yards per run (the first four yards of a run count in full, the next six count half, and the rest don't
  count, so one long run can't make a grade), the share of first-down plays that add expected points, the share of
  plays that go for 20 yards through the air or 12 on the ground, and the share of possessions that reach the
  opponent's 40. Plays after a game is out of hand are left out of the first three.
* Plays: how many pass and run plays the two offenses ran, for the totals model's pace rating.
* Experience (college): the rushing and receiving yards that the players who have shown up for a team this season
  gained in past seasons, at any school. It covers returning players and transfers, and it's known before each game
  from the box scores of the games before it.

ratings.track turns the first two into one rating per team. research/play_grades.md has the tests behind all three.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import COLLEGE
from .epa import offense_plays

# A lead this big, by quarter, puts a game out of hand (the usual garbage-time cutoffs)
OUT_OF_HAND = {1: 43, 2: 37, 3: 27, 4: 21}
BIG_PASS, BIG_RUN, CHANCE_YL = 20, 12, 40
# For each part: the home team's usual edge, how many points of margin one unit is worth, and how many plays (or
# possessions) each team needs before the part counts. A part's points per unit make its spread across games match the
# margin's. All from finished games, 2008 to 2025.
PARTS = ({"rush": (0.1847, 21.1, 5), "first": (0.0341, 121.1, 5), "big": (0.0154, 293.9, 15), "chance": (0.0571, 80.5, 4)}
         if COLLEGE else
         {"rush": (0.0221, 15.9, 5), "first": (0.0098, 98.6, 5), "big": (0.0045, 259.8, 15), "chance": (0.0288, 62.0, 4)})
MIN_PLAYS = 20          # a team with fewer listed plays than this has a broken play-by-play


def team_parts(P: pd.DataFrame) -> pd.DataFrame:
    """Each part of the play grade per team per game: its rate and (``n_`` columns) how many plays it rests on, plus
    ``plays``. ``P`` is the play table after epa.prepare and epa.add_epa."""
    p = P[P["off"].notna()]
    ev = p["event_id"]
    lead = (p.groupby("event_id")["hs_c"].shift().fillna(0) - p.groupby("event_id")["as_c"].shift().fillna(0)).abs()
    close = lead <= p["q"].clip(1, 4).map(OUT_OF_HAND).fillna(OUT_OF_HAND[4])
    o = offense_plays(p.assign(close=close))
    key = [o["event_id"], o["off"]]
    yds = pd.to_numeric(o["yds"], errors="coerce").fillna(0.0)
    run, near, first = o["kind"].eq("rush"), o["close"], o["down"].eq(1)
    gain = yds.clip(-4, 4) + 0.5 * (yds - 4).clip(0, 6)
    big = np.where(run, yds >= BIG_RUN, yds >= BIG_PASS)
    s = pd.DataFrame({"plays": 1.0, "n_rush": run & near, "rush": gain * (run & near), "n_first": first & near,
                      "first": o["success"].fillna(0) * (first & near), "n_big": near, "big": big & near}).astype(float)
    out = s.groupby(key).sum()
    # possessions: a run of plays by one offense in one half
    d = p[p["kind"].isin(["pass", "rush", "special"]) & p["down"].ge(1) & p["yl100"].notna()]
    new = ((d["event_id"] != d["event_id"].shift()) | (d["off"] != d["off"].shift()) | (d["half"] != d["half"].shift()))
    g = d.groupby(new.fillna(True).astype(int).cumsum())
    pos = pd.DataFrame({"event_id": g["event_id"].first(), "off": g["off"].first(), "far": g["yl100"].min()})
    c = (pos["far"] <= CHANCE_YL).astype(float).groupby([pos["event_id"], pos["off"]]).agg(["sum", "size"])
    out["chance"], out["n_chance"] = c["sum"], c["size"].astype(float)
    for k in PARTS:
        out[k] = out[k] / out[f"n_{k}"].where(out[f"n_{k}"] > 0)
    out.index.names = ["event_id", "team"]
    return out.reset_index()


def game_grades(games: pd.DataFrame, P: pd.DataFrame) -> pd.DataFrame:
    """One row per finished game: ``play`` (the home team's play grade in points, with the usual home edge taken out,
    so two even teams average zero) and ``plays`` (both offenses' plays). Missing when the play-by-play is."""
    g = games[games["home_pts"].notna()]
    t = team_parts(P).set_index(["event_id", "team"])
    h = t.reindex(pd.MultiIndex.from_arrays([g["event_id"], g["home_id"]])).reset_index(drop=True)
    a = t.reindex(pd.MultiIndex.from_arrays([g["event_id"], g["away_id"]])).reset_index(drop=True)
    at_home = np.where(g["neutral"].fillna(False).astype(bool), 0.0, 1.0)
    z = pd.DataFrame({k: ((h[k] - a[k]) - edge * at_home).where((h[f"n_{k}"] >= n) & (a[f"n_{k}"] >= n)) * per
                      for k, (edge, per, n) in PARTS.items()})
    full = (h["plays"] > MIN_PLAYS) & (a["plays"] > MIN_PLAYS)
    return pd.DataFrame({"event_id": g["event_id"].to_numpy(), "play": z.mean(axis=1).to_numpy(),
                         "plays": (h["plays"] + a["plays"]).where(full).to_numpy()})


# ------------------------------------------------------------------ college: experience
OLDER = 0.5             # each season further back counts half as much as the one after it
PER_YDS = 3000.0        # about what a team's backs and receivers gain in a season
QB_ATT = 40             # a season with more passes than this is a quarterback's, and quarterbacks have their own input


def experience(box: pd.DataFrame, games: pd.DataFrame, current: int) -> tuple[pd.DataFrame, dict[str, float]]:
    """College: the two teams' experience before each finished game (h, a), and each team's latest in season ``current``.
    The value is the square root of past yards (in seasons' worth), since the first returning starter says more than
    the fifth. A team that hasn't played yet this season has none: the box scores can't say who's on it. ``box`` is the
    parsed player box scores."""
    g = games[games["home_pts"].notna()].sort_values("date")
    b = box[["event_id", "team_id", "athlete_id", "rec_yds", "rush_yds", "pass_att"]].merge(g[["event_id", "season"]], on="event_id")
    b["yds"] = b["rec_yds"].fillna(0).clip(lower=0) + b["rush_yds"].fillna(0).clip(lower=0)
    by = b.groupby(["season", "athlete_id"]).agg(yds=("yds", "sum"), att=("pass_att", "sum"))
    by = by["yds"].where(by["att"] <= QB_ATT, 0.0)
    gained = {int(s): dict(zip(d.index.get_level_values(1), d)) for s, d in by.groupby(level=0)}
    who = b.groupby(["event_id", "team_id"])["athlete_id"].agg(list).to_dict()
    past: dict[str, float] = {}
    seen: dict[str, set] = {}
    season, rows = None, []

    def value(t: str) -> float:
        return float(np.sqrt(sum(past.get(x, 0.0) for x in seen[t]) / PER_YDS)) if t in seen else np.nan
    for r in g.itertuples():
        if r.season != season:
            if season is not None:      # fold the finished season in, with everything before it at half weight
                last = gained.get(season, {})
                past = {x: OLDER * past.get(x, 0.0) + last.get(x, 0.0) for x in set(past) | set(last)}
            season, seen = r.season, {}
        rows.append((r.event_id, value(r.home_id), value(r.away_id)))
        for t in (r.home_id, r.away_id):
            if (r.event_id, t) in who:
                seen.setdefault(t, set()).update(who[(r.event_id, t)])
    return pd.DataFrame(rows, columns=["event_id", "h", "a"]), {t: value(t) for t in seen} if season == current else {}
