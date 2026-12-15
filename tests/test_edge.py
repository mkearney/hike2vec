"""The edge model: the slope of result-minus-line on forecast-minus-line, and the season-by-season replay."""
import numpy as np
import pandas as pd

from hike2vec import edge as E


def games(n=6000, b=0.3, seed=0):
    rng = np.random.default_rng(seed)
    gap = rng.normal(0, 4, n)
    return gap, b * gap + rng.normal(0, 13, n), np.repeat(np.arange(2014, 2026), n // 12)


def test_slope_recovers_what_the_forecast_adds():
    gap, resid, _ = games(60000)
    b, se = E.slope(gap, resid)
    assert abs(b - 0.3) < 4 * se and se < 0.02
    assert E.slope(np.zeros(5), np.ones(5))[0] == 0.0          # no gap, no slope


def test_record_counts_wins_losses_and_return_at_the_price():
    r = E.record(np.array([1, 1, -1, -1, 1]), np.array([3.0, -2.0, -1.0, 4.0, 0.0]))   # the last one is a push
    assert (r["n"], r["w"], r["l"]) == (4, 2, 2) and r["win"] == 0.5
    assert np.isclose(r["roi"], (2 * 100 / 110 - 2) / 4, atol=1e-4)


def test_fit_market_replays_only_with_earlier_seasons():
    gap, resid, season = games()
    m = E.fit_market(gap, resid, season)
    assert 0.2 < m["b"] < 0.4 and 12 < m["sd"] < 14 and m["cap"] >= 9
    assert m["replay"]["seasons"] == [2017, 2025]              # the first three seasons only train
    assert m["replay"]["bets"]["n"] < m["replay"]["picks"]["n"]
    assert m["replay"]["bets"]["win"] > m["replay"]["picks"]["win"] > 0.5   # a real edge shows, most where the gap is big
    assert E.fit_market(gap[:50], resid[:50], season[:50]) is None          # too few games to fit
    flat = E.fit_market(gap, resid - 0.3 * gap - 0.2 * gap, season)         # the line knows more than we do
    assert flat["b"] == 0.0 and flat["replay"]["bets"]["n"] == 0            # b never goes below zero, and nothing is a bet


def test_table_uses_sportsbook_lines_only():
    bt = pd.DataFrame({"season": [2015, 2016, 2025, 2025], "event_id": ["1", "2", "3", "4"], "margin": [7.0, -3.0, 10.0, 1.0],
                       "blend": [4.0, 1.0, 6.0, 0.0], "total_pred": [44.0, 50.0, 41.0, 47.0], "total": [51.0, 38.0, 45.0, 50.0],
                       "home_line": [0.0] * 4, "line_provider": ["x"] * 4})
    lines = pd.DataFrame({"event_id": ["1", "2", "3", "4"], "home_line": [-3.0, -2.5, -4.5, 3.0],
                          "total_line": [45.5, 47.0, 43.5, None], "line_provider": ["consensus", "consensus", "Draft Kings", "numberfire"]})
    close = pd.DataFrame({"season": [2015], "event_id": ["1"], "home_line": [-2.0]})
    t = E.table(bt, lines, close).set_index("event_id")
    assert t.loc["1", "gap_spread"] == 2.0 and t.loc["1", "resid_spread"] == 5.0     # the books' close, not the stored line
    assert np.isnan(t.loc["2", "gap_spread"]) and np.isnan(t.loc["4", "gap_spread"])  # a rating site's line doesn't count
    assert t.loc["3", "gap_spread"] == 1.5 and t.loc["3", "gap_total"] == -2.5 and t.loc["3", "resid_total"] == 1.5


def test_market_total_moves_the_line_toward_ours_by_b():
    assert np.allclose(E.market_total([51.5, 44.0], [44.9, 50.0], 0.1), [50.84, 44.6])
    assert np.allclose(E.market_total([51.5], [44.9], -0.2), [51.5])          # b never goes below zero
    assert np.isnan(E.market_total([np.nan], [44.9], 0.1)).all()              # no line, no market-aware total


def test_fit_market_total_grades_on_games_with_open_and_close():
    rng = np.random.default_rng(0)
    n = 3000
    truth = rng.normal(45, 4, n)
    open_ = truth + rng.normal(0, 2, n)
    close = truth + rng.normal(0, 1, n)                     # the close knows more than the open
    bt = pd.DataFrame({"season": np.repeat(np.arange(2014, 2026), n // 12), "event_id": np.arange(n).astype(str),
                       "total_pred": truth + rng.normal(0, 3, n), "total": truth + rng.normal(0, 13, n)})
    totals = pd.DataFrame({"event_id": np.arange(n).astype(str), "total_open": open_, "total_close": close})
    r = E.fit_market_total(bt, totals)
    assert r["n"] == n and r["seasons"] == [2014, 2025]
    assert r["rmse"]["close"] < r["rmse"]["open"] and r["rmse"]["market_aware"] < r["rmse"]["ours"]
    assert r["move_from_open"] > 0.5                       # a move toward the truth shows up in the final
    assert E.fit_market_total(bt, None) is None and E.fit_market_total(bt.head(50), totals) is None
