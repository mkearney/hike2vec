"""The league's tiebreakers against the real playoff seeds, and the check for seeds that can't change.

nfl_seasons.json has every regular season since 2002: the games, as home-away-result (W, L, or T for the home team), and
each conference's playoff seeds, by team id.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from hike2vec import playoffs

SEASONS = json.loads(Path(__file__).with_name("nfl_seasons.json").read_text())
I = playoffs.IDX
WIN = {"W": 1.0, "L": 0.0, "T": 0.5}


def games(season):
    return [g.split("-") for g in SEASONS[season]["games"].split()]


def record(rows):
    R = playoffs.Record()
    for h, a, x in rows:
        R.add(I[h], I[a], WIN[x])
    return R


@pytest.mark.parametrize("season", SEASONS)
def test_seeds_match_the_real_ones(season):
    real, used = SEASONS[season]["seeds"], set()
    got = playoffs.seed(record(games(season)), np.random.default_rng(0), len(real["AFC"]), used=used)
    assert {c: [playoffs.TEAMS[i] for i in s] for c, s in got.items()} == real
    assert "coin" not in used


def test_conference_ties_take_one_team_a_division_and_need_a_sweep():
    R = playoffs.Record()
    bills, jets, ravens, colts = I["2"], I["20"], I["33"], I["11"]
    R.add(jets, ravens, 1.0)                 # the Jets beat the Ravens, but the Bills won the season series with the Jets
    R.add(bills, jets, 1.0)
    R.add(bills, jets, 1.0)
    R.add(ravens, bills, 1.0)
    for t, w, l in ((bills, 1, 2), (jets, 2, 1), (ravens, 2, 2)):          # NFC games that leave all three 3-3
        for k in range(w + l):
            R.add(t, I["22"], float(k < w))
    assert R.w[[bills, jets, ravens]].tolist() == [3, 3, 3] and R.g[[bills, jets, ravens]].tolist() == [6, 6, 6]
    used = set()
    assert playoffs.rank([jets, bills, ravens], R, np.random.default_rng(0), False, used=used) == [ravens, bills, jets]
    # two of three beaten isn't a sweep, so head-to-head doesn't separate these
    R = playoffs.Record()
    R.add(jets, ravens, 1.0)
    R.add(ravens, colts, 1.0)
    assert playoffs._sweep(R, [jets, ravens, colts]).tolist() == [0.5, 0.5, 0.5]
    R.add(jets, colts, 1.0)
    assert playoffs._sweep(R, [jets, ravens, colts]).tolist() == [1.0, 0.5, 0.0]


def frames(season, last=16):
    """The season with its last 16 games (week 17 before 2021, week 18 since) still to play."""
    d = pd.DataFrame(games(season), columns=["home_id", "away_id", "res"])
    d["margin"] = d["res"].map({"W": 7, "L": -7, "T": 0})
    return d.iloc[:-last], d.iloc[-last:]


@pytest.mark.parametrize("season", ["2012", "2016", "2017", "2025"])
def test_settled_seeds_hold_in_random_finishes(season):
    done, final = frames(season)
    s = playoffs.settled(done, final, int(season))
    rng, base = np.random.default_rng(3), [tuple(x) for x in done[["home_id", "away_id", "res"]].to_numpy()]
    n, seen = len(SEASONS[season]["seeds"]["AFC"]), {t: set() for t in playoffs.TEAMS}
    for _ in range(300):
        res = rng.choice(["W", "L"], len(final))
        out = playoffs.seed(record(base + list(zip(final["home_id"], final["away_id"], res))), rng, n)
        for t in playoffs.TEAMS:
            seen[t].add(next((k + 1 for x in out.values() for k, i in enumerate(x) if i == I[t]), 0))
    assert all(seen[t] == {k} for t, k in s.items())
    # and nothing that never moved in 300 finishes is missed, except seeds that move only in rare ones
    assert sum(len(x) == 1 for x in seen.values()) - len(s) <= 2


def test_ties_that_need_strength_of_victory_settle_seeds():
    """Before the last week of 2012, the Colts had the 5 seed and the Bengals the 6 seed. In 2025 the Rams' seed could still
    move: a tie went to strength of victory, which other teams' games changed."""
    s = playoffs.settled(*frames("2012"), 2012)
    assert s["11"] == 5 and s["4"] == 6
    assert "14" not in playoffs.settled(*frames("2025"), 2025)
