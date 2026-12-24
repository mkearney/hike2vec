"""Fixes from the December 2026 model review: no future information in college level priors, contract years,
stored forecasts, the edge replay, or the CFP simulation's title games."""
import numpy as np
import pandas as pd

from hike2vec import cfp, edge, export, pipeline, ratings, roster


def games(rows):
    """rows: (season, week, home, away, home_pts, away_pts)"""
    return pd.DataFrame([{"event_id": str(i), "season": s, "week": w, "stype": 2, "round": None,
                          "date": pd.Timestamp(f"{s}-09-01", tz="UTC") + pd.Timedelta(weeks=w), "home_id": h,
                          "away_id": a, "home_pts": hp, "away_pts": ap, "neutral": False}
                         for i, (s, w, h, a, hp, ap) in enumerate(rows)])


def test_level_prior_follows_each_season():
    # team "U" was FCS in 2020 and moved up to FBS in 2021
    members = {2020: {"U": {"level": "FCS"}, "F": {"level": "FBS"}}, 2021: {"U": {"level": "FBS"}, "F": {"level": "FBS"}}}
    prior = pipeline.level_prior(members)
    assert ratings.level(prior, "U", 2020) == pipeline.LEVEL_MEAN["FCS"]
    assert ratings.level(prior, "U", 2021) == 0.0
    assert ratings.level(prior, "U", 2023) == 0.0                  # a later season takes the latest one before it
    assert ratings.level(prior, "U", 2018) == pipeline.LEVEL_MEAN["FCS"]   # an earlier one takes the earliest
    assert ratings.level({"X": -25.0}, "X", 2020) == -25.0          # a flat prior still works
    g = games([(2020, 1, "F", "U", 30, 10), (2021, 1, "F", "U", 20, 17)])
    pre, _ = ratings.elo(g, prior)
    assert pre["elo_a"].iloc[0] == 1505.0 + 25.0 * pipeline.LEVEL_MEAN["FCS"]   # starts where FCS teams start
    kp, _ = ratings.kalman(g, prior=prior)
    assert kp["kal_a"].iloc[0] == pipeline.LEVEL_MEAN["FCS"]
    # between seasons, the rating regresses toward the new level, not the old one
    U20 = kp["kal_a"].iloc[0]
    assert kp["kal_a"].iloc[1] > U20


def test_extension_covers_the_years_it_adds(tmp_path, monkeypatch):
    hist = [{"contract_type": "Drafted", "year_signed": 2016.0, "yrs": 4.0, "apy": 1.0},
            {"contract_type": "Extension", "year_signed": 2019.0, "yrs": 2.0, "apy": 20.0}]
    path = tmp_path / "c.parquet"
    pd.DataFrame({"gsis_id": ["P1"], "contract_history": [hist]}).to_parquet(path)
    monkeypatch.setattr(roster, "_file", lambda *a, **k: str(path))
    s = roster.shares().set_index("season")["share"]
    # the rookie deal, then 2020 and 2021, and one season past the end in case the next deal isn't on file yet
    assert sorted(s.index) == [2016, 2017, 2018, 2019, 2020, 2021, 2022]
    assert np.isclose(s[2019], 1.0 / roster.CAP[2016])            # signed in 2019, counts from 2020
    assert np.isclose(s[2021], 20.0 / roster.CAP[2019])


def test_only_games_not_yet_started_store_a_forecast():
    now = pd.Timestamp("2026-11-29T19:00Z")
    t = pd.DataFrame({"date": ["2026-11-29T18:00Z", "2026-11-29T21:25Z", "2026-12-06T18:00Z"]})
    assert export.pregame_rows(t, now).tolist() == [False, True, True]


def test_edge_replay_uses_no_later_season():
    rng = np.random.default_rng(3)
    seasons = np.repeat(np.arange(2014, 2026), 500)
    gap = 3 * rng.standard_t(2, len(seasons))           # heavy tails, so the cap matters
    resid = 0.1 * gap + rng.normal(0, 13, len(seasons))
    last = seasons == 2025
    resid[last] = 0.0                                  # pushes: the last season adds nothing to the record

    def replay(scale):
        g = gap.copy()
        g[last] *= scale                               # the last season's gaps change the full-sample cap
        return edge.fit_market(g, resid, seasons)["replay"]["bets"]
    assert replay(1.0) == replay(20.0)


def test_cfp_title_games_are_not_priced_as_playoff_games():
    teams = [str(i) for i in range(16)]
    conf = {t: ("SEC" if int(t) < 8 else "Big Ten") for t in teams}
    power = {t: 20.0 - 2 * int(t) for t in teams}
    done = pd.DataFrame(columns=["home_id", "away_id", "neutral", "margin"])
    rem = pd.DataFrame(columns=["home_id", "away_id", "neutral"])
    ccgs = {"SEC": {"teams": ["0", "1"], "neutral": True}, "Big Ten": {"teams": ["8", "9"], "neutral": True}}
    calls = []

    def fn(h, a, n, p):
        calls.append((frozenset((h, a)), p))
        return power[h] - power[a]
    cfp.simulate(teams, teams, conf, done, rem, ccgs, fn, 16.0, {t: 2.0 for t in teams}, power, 6.0, n_sims=50)
    for pair in (frozenset(("0", "1")), frozenset(("8", "9"))):   # the two title games (they can meet again later)
        assert (pair, False) in calls
