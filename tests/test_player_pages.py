"""Player pages: Value and Impact for every season row and the career line (export._career_total)."""
import pandas as pd
import pytest

from hike2vec import defenders, export, players


def test_value_impact_is_the_shrunk_rate_and_points_over_a_backup():
    k, prior = players.ROLE["db"]
    val, imp = players.value_impact(0, 0.0, 10, "db")
    assert val == pytest.approx(prior) and imp == pytest.approx(0.0)       # no plays: a little below average, worth nothing
    val, imp = players.value_impact(500, 50.0, 17, "db")
    assert val == pytest.approx((50.0 + k * prior) / (500 + k))
    assert imp == pytest.approx((val - players.BACKUP["db"]) * 500 / 17)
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


def test_postseason_value_starts_from_the_regular_season():
    k, backup = players.ROLE["db"][0], players.BACKUP["db"]
    val, imp = players.value_impact(100, 20.0, 3, "db", 0.15)
    assert val == pytest.approx((20.0 + k * 0.15) / (100 + k)) and imp == pytest.approx((val - backup) * 100 / 3)
    rep = pd.DataFrame({"athlete_id": "7", "season": 2026, "team_id": ["1", "2"], "role": "db", "n": [300, 200], "epa_rel": [30.0, 20.0]})
    v = players.season_values(rep)
    assert v.at[("db", 2026, "7")] == pytest.approx(players.shrunk(500, 50.0, "db"))        # both teams together
    box = pd.DataFrame({"season": 2026, "event_id": ["8", "9"], "athlete_id": ["7", "8"], "team_id": "2", "name": ["A", "B"]})
    post = pd.DataFrame({"athlete_id": ["7", "8"], "season": 2026, "team_id": "2", "role": "db", "n": 40, "epa": 9.0, "epa_rel": 8.0, "g": 1})
    t = players.season_table(box, post, 2026, v).set_index("athlete_id")
    assert t.at["7", "db_val"] == pytest.approx((8.0 + k * v.iloc[0]) / (40 + k))
    assert t.at["8", "db_val"] == pytest.approx(players.shrunk(40, 8.0, "db"))              # no regular season: the usual start
    total = export._career_total([{"g": 3, "db_n": 100, "_rel_db": 20.0}], 0.0, {"db_val": 0.15})
    assert total["db_val"] == round(val, 3) and total["db_imp"] == round(imp, 2)


def test_league_average_covers_games_left_out():
    P = pd.DataFrame({"event_id": ["1", "1", "2", "2"], "season": 2026, "kind": "pass", "passer_id": ["7", "8", "7", "8"], "rusher_id": None,
                      "target_id": None, "off": ["1", "2", "1", "2"], "sack": False, "kneel": False, "spike": False, "no_play": False, "epa": [1.0, 0.0, 3.0, 0.0], "success": 1.0})
    every, late = players.role_epa(P), players.role_epa(P, {"2"})
    pick = lambda t: t[t["athlete_id"] == "7"].iloc[0]  # noqa: E731
    assert pick(every)["n"] == 2 and pick(every)["epa_rel"] == 2.0                          # 4 points on 2 plays, average 1
    assert pick(late)["n"] == 1 and pick(late)["epa_rel"] == 2.0                            # 3 points against the same 1


def test_wpa_table_splits_by_part_of_the_season():
    W = pd.DataFrame({"athlete_id": ["7", "8", "9"], "g": [20, 17, 1], "snaps": [1300, 900, 12], "wpa": [2.0, 0.5, 0.1],
                      "post_g": [3, 0, 1], "post_snaps": [200, 0, 12], "post_wpa": [0.75, 0.0, 0.1]})
    reg, post = export._part(W, False).set_index("athlete_id"), export._part(W, True).set_index("athlete_id")
    assert reg.index.tolist() == ["7", "8"] and reg.loc["7", ["g", "snaps", "wpa"]].tolist() == [17, 1100, 1.25]
    assert post.index.tolist() == ["7", "9"] and post.loc["7", ["g", "snaps", "wpa"]].tolist() == [3, 200, 0.75]
