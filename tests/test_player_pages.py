"""Player pages: Value and Impact for every season row and the career line (export._career_total)."""
import pytest

from hike2vec import defenders, export, players


def test_value_impact_is_the_shrunk_rate_and_points_over_a_backup():
    k, prior = players.ROLE["db"]
    val, imp = players.value_impact(0, 0.0, 10, "db")
    assert val == pytest.approx(prior) and imp == pytest.approx(0.0)       # no plays: a typical backup
    val, imp = players.value_impact(500, 50.0, 17, "db")
    assert val == pytest.approx((50.0 + k * prior) / (500 + k))
    assert imp == pytest.approx((val - prior) * 500 / 17)
    assert players.value_impact(10, 1.0, 0, "rush")[1] == pytest.approx(players.value_impact(10, 1.0, 1, "rush")[1])


def test_career_line_shrinks_once_over_every_play():
    rows = [{"g": 17, "db_n": 600, "_rel_db": 60.0, "rush_n": 40, "_rel_rush": 4.0},
            {"g": 16, "db_n": 550, "_rel_db": 33.0},
            {"g": 2}]                                    # a season with no plays still counts its games
    t = export._career_total(rows, 0.0)
    val, imp = players.value_impact(1150, 93.0, 35, "db")
    assert t["g"] == 35 and t["db_n"] == 1150
    assert t["db_val"] == round(val, 3) and t["db_imp"] == round(imp, 2)
    assert t["rush_n"] == 40 and "tgt_n" not in t and "def_g" not in t


def test_career_line_for_a_defender_uses_each_seasons_replacement_level():
    prior = 0.3
    rows = [{"g": 17, "def_g": 17, "_def_epa": 20.0, "_def_val": 1.0, "_def_imp": 0.6},    # replacement 0.4
            {"g": 10, "def_g": 8, "_def_epa": 4.0, "_def_val": 0.5, "_def_imp": -0.1},     # replacement 0.6
            {"g": 5, "def_g": 5, "_def_epa": 1.0, "_def_val": 0.4}]                       # no Impact: left out
    t = export._career_total(rows, prior)
    val = defenders.rate(24.0, 25, prior)
    assert t["def_g"] == 25 and t["def_val"] == round(val, 2)
    assert t["def_imp"] == round(val - (17 * 0.4 + 8 * 0.6) / 25, 2)
