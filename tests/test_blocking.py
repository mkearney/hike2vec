"""Linemen's ratings (hike2vec/blocking.py): telling linemates apart by the plays with and without each one, and by the
pass rushers they face."""
import numpy as np
import pandas as pd
import pytest

from hike2vec import blocking


def _lineups(good=0.3, seasons=(2024, 2025), seed=0):
    """Two teams. Team 1 has a good tackle, "a", who misses a third of the games. "b" plays every game next to him."""
    rng = np.random.default_rng(seed)
    out = []
    for s in seasons:
        for g in range(60):
            for off, de in (("1", "2"), ("2", "1")):
                line = (["a"] if off == "1" and g % 3 else ["sub"] if off == "1" else ["x"]) + (["b"] if off == "1" else ["y"])
                for kind in ("pass", "run"):
                    e = 30 * (good * ("a" in line)) + rng.normal(0, 3)
                    out.append((f"{s}{g}", s, off, de, kind, f"q{off}", ";".join(line), "1;1", 30, e))
    return pd.DataFrame(out, columns=["event_id", "season", "off", "def", "kind", "qb", "line", "share", "n", "e"])


NONE = pd.DataFrame(columns=["season", "athlete_id", "db", "beat"])


def test_the_lineman_whose_absence_hurts_is_rated_over_his_linemate():
    r = blocking.ratings(_lineups(), NONE, 2025)
    assert r.loc["a", "pass"] > 0.03 and r.loc["a", "pass"] > r.loc["b", "pass"] + 0.03 and r.loc["a", "run"] > r.loc["b", "run"]
    assert r.loc["sub", "pass"] < r.loc["b", "pass"]


def test_a_bad_offense_isnt_blamed_on_the_linemen_who_stay():
    R = _lineups(good=0.0, seasons=range(2020, 2026))
    bad = R.assign(e=R["e"] - 0.3 * R["n"] * (R["off"] == "1"))          # every play for team 1, whoever is out there
    a, b = blocking.ratings(R, NONE, 2025), blocking.ratings(bad, NONE, 2025)
    assert (b - a).abs().max().max() < 0.003


def test_ratings_never_look_ahead():
    R = _lineups()
    later = R.assign(e=R["e"].where(R["season"] == 2024, -R["e"]))
    a, b = blocking.ratings(R, NONE, 2024), blocking.ratings(later, NONE, 2024)
    pd.testing.assert_frame_equal(a, b)


def test_a_lineman_starts_from_the_pressures_he_was_likely_beaten_for():
    B = pd.DataFrame({"season": 2025, "athlete_id": ["a", "b"], "db": 500.0, "beat": [20.0, -20.0]})
    p = blocking.prior(B, 2025)
    assert p["a"] == pytest.approx(-20 / (500 + blocking.PRESSURE_PAD) * blocking.PRESSURE) and p["b"] == -p["a"]
    flat = _lineups(good=0.0)
    r = blocking.ratings(flat, B, 2025)
    assert r.loc["b", "pass"] > r.loc["a", "pass"]
    assert r["run"].to_numpy() == pytest.approx(blocking.ratings(flat, NONE, 2025)["run"].to_numpy())     # passes only


def test_an_edge_rusher_who_gets_more_than_usual_counts_against_the_tackle():
    snaps, plays = [], []
    for g in range(6):
        for off, de in (("1", "2"), ("2", "1")):
            plays.append((str(g), off, de, "pass", 40))
            snaps += [(str(g), off, f"{off}{p}", "OL", p, 1.0, 0.0) for p in "TGC"]
            snaps += [(str(g), de, f"{de}e", "LB", "edge", 0.0, 1.0), (str(g), de, f"{de}i", "DL", "inside", 0.0, 1.0)]
    snaps = pd.DataFrame(snaps, columns=["event_id", "team_id", "athlete_id", "grp", "spot", "off", "def"])
    plays = pd.DataFrame(plays, columns=["event_id", "off", "def", "kind", "n"])
    got = pd.Series({(str(g), a): v for g in range(6) for a, v in (("2e", 8.0 if g == 0 else 2.0), ("1e", 2.0), ("2i", 1.0), ("1i", 1.0))})
    B = blocking.beaten(got, snaps, plays).set_index("athlete_id")
    assert B["db"].tolist() == [240.0] * 6
    assert B.groupby(lambda a: a[0])["beat"].sum().abs().max() < 1e-9          # only against his own linemates
    assert B.loc["1T", "beat"] > B.loc["2T", "beat"]


def test_rows_from_snap_counts_leave_out_plays_that_dont_count():
    P = pd.DataFrame({"event_id": "9", "season": 2026, "off": "1", "def": "2", "kind": ["pass", "rush", "rush", "pass", "special"], "down": [1, 2, 3, 1, 4],
                      "no_play": [False, False, False, True, False], "kneel": [False, False, True, False, False], "spike": False,
                      "passer_id": ["15", None, None, "15", None], "epa": [9.0, 0.59, -1.0, 2.0, 0.0]})
    snaps = pd.DataFrame({"event_id": "9", "team_id": "1", "athlete_id": ["a", "b", "c"], "grp": ["OL", "OL", "WR"], "off": [1.0, 0.25, 1.0]})
    r = blocking.rows(P, snaps).set_index("kind")
    assert r["n"].to_dict() == {"pass": 1, "run": 1} and set(r["qb"]) == {"15"} and set(r["line"]) == {"a;b"} and set(r["share"]) == {"1.0;0.25"}
    assert r.loc["pass", "e"] == pytest.approx(blocking.CLIP / blocking.OUR_EPA) and r.loc["run", "e"] == pytest.approx(0.5)
