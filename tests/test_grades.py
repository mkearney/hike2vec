"""Play grades and experience (hike2vec/grades.py): which plays count toward each part, how a game's grade is put
together, and which past yards count toward a college team's experience."""
import numpy as np
import pandas as pd
import pytest

from hike2vec import grades


def plays(rows, event_id="g"):
    """rows: (offense, kind, down, yl100, yards, epa[, extras]) in order, all in the first half unless extras say so"""
    out = []
    for i, r in enumerate(rows):
        off, kind, down, yl, yds, epa, *x = r
        out.append({"event_id": event_id, "i": i, "off": off, "kind": kind, "down": down, "yl100": yl, "yds": yds, "epa": epa,
                    "success": float(epa > 0) if epa == epa else np.nan, "q": 1, "half": 1, "hs_c": 0.0, "as_c": 0.0,
                    "kneel": False, "spike": False, "no_play": False, **(x[0] if x else {})})
    return pd.DataFrame(out)


def test_each_part_counts_the_right_plays():
    late = {"q": 4, "half": 2, "hs_c": 30.0}                          # H is up 30 in the 4th quarter from here on
    p = plays([("H", "rush", 1, 75, 8, 0.4), ("H", "rush", 2, 67, 25, 1.5), ("H", "pass", 1, 42, 15, 0.9),
               ("H", "pass", 1, 27, 20, 2.0), ("A", "rush", 1, 75, -6, -0.8), ("A", "pass", 2, 81, 4, -0.2),
               ("A", "rush", 3, 77, 0, np.nan, {"kneel": True}), ("H", "pass", 1, 60, 0, -0.3, late),
               ("H", "rush", 1, 60, 60, 5.0, late), ("A", "special", 4, 55, 40, 0.0, late)])
    t = grades.team_parts(p).set_index("team")
    h, a = t.loc["H"], t.loc["A"]
    # the first four yards count in full, the next six half, and the rest nothing; losses stop at four yards
    assert h["rush"] == pytest.approx((4 + 2 + 4 + 3) / 2) and h["n_rush"] == 2 and a["rush"] == -4
    # out of hand: the 30-point lead takes the last run and its yards out, but not the play that ran before it showed
    assert h["first"] == pytest.approx(3 / 4) and h["n_first"] == 4
    assert h["big"] == pytest.approx(2 / 5) and a["big"] == 0 and a["n_big"] == 2        # the kneel doesn't count
    assert h["plays"] == 6 and a["plays"] == 2                        # pace counts every pass and run
    # possessions: H reached the 40 once and then started a new half at the 60; A's punt is a possession of its own
    assert (h["chance"], h["n_chance"]) == (0.5, 2) and (a["chance"], a["n_chance"]) == (0.0, 2)


def _full_game(home_edge: float, event_id="g"):
    """Forty plays a side. The home team's plays gain more, by ``home_edge`` yards."""
    rows = []
    for k in range(16):
        off = "H" if k % 2 == 0 else "A"
        gain = 4 + (home_edge if off == "H" else 0)
        rows += [(off, "rush" if d == 1 else "pass", d, 75 - 5 * d, gain, 0.1 if gain > 3 else -0.1) for d in (1, 2, 3, 1, 2)]
    return plays(rows, event_id)


def _games(neutral=False, ids=("g",)):
    return pd.DataFrame({"event_id": list(ids), "home_id": "H", "away_id": "A", "neutral": neutral, "home_pts": 20.0, "away_pts": 17.0})


def test_game_grade_is_in_points_and_takes_out_the_home_edge():
    even, better = (grades.game_grades(_games(), _full_game(e)).iloc[0] for e in (0, 2))
    assert better["play"] > even["play"]
    assert even["play"] == pytest.approx(np.mean([-edge * per for edge, per, _ in grades.PARTS.values()]))
    assert grades.game_grades(_games(neutral=True), _full_game(0)).iloc[0]["play"] == pytest.approx(0)
    assert even["plays"] == 80


def test_a_broken_play_by_play_has_no_grade():
    g = _games(ids=("g", "short", "none"))
    P = pd.concat([_full_game(0), plays([("H", "rush", 1, 75, 4, 0.1), ("A", "pass", 1, 75, 4, 0.1)], "short")])
    r = grades.game_grades(g, P).set_index("event_id")
    assert r["play"].notna().tolist() == [True, False, False] and r["plays"].notna().tolist() == [True, False, False]


def test_experience_follows_players_and_never_looks_ahead():
    box = pd.DataFrame([("1", "T", "back", 0, 1000, 0), ("1", "T", "passer", 0, 400, 300), ("1", "U", "end", 900, 0, 0),
                        ("2", "T", "back", 0, 100, 0), ("2", "U", "rookie", 50, 0, 0),
                        ("3", "T", "end", 60, 0, 0), ("4", "T", "back", 0, 10, 0)],
                       columns=["event_id", "team_id", "athlete_id", "rec_yds", "rush_yds", "pass_att"])
    g = pd.DataFrame({"event_id": list("1234"), "season": [2023, 2024, 2024, 2025], "home_id": "T", "away_id": "U",
                      "date": ["2023-09-01", "2024-09-01", "2024-09-08", "2025-09-01"], "home_pts": 1.0})
    e, now = grades.experience(box, g, 2025)
    e = e.set_index("event_id")
    val = lambda y: np.sqrt(y / grades.PER_YDS)  # noqa: E731
    assert e.loc[["1", "2", "4"]].isna().all(axis=None)              # nobody has played yet this season
    assert e.loc["3", "h"] == pytest.approx(val(1000))               # the back; a quarterback's runs don't count
    assert e.loc["3", "a"] == 0                                      # U has only a rookie so far
    # the receiver moved to T: 900 yards from two seasons ago count half, and 60 from last season in full, once seen
    assert now == {"T": pytest.approx(val(0.5 * 1000 + 100))}
    assert grades.experience(box, g, 2026)[1] == {}                  # a new season starts with nobody seen
