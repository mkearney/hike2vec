"""Rating engines (NFL settings): Elo and the Kalman rating move the right way and reset between seasons, and the
adjusted ratings' recency weights halve every four weeks."""
import numpy as np
import pandas as pd

from hike2vec import ratings


def games(rows):
    """rows: (season, week, home, away, home_pts, away_pts[, neutral])"""
    out = []
    for i, r in enumerate(rows):
        s, w, h, a, hp, ap, *n = r
        out.append({"event_id": str(i), "season": s, "week": w, "stype": 2, "round": None,
                    "date": pd.Timestamp(f"{s}-09-01", tz="UTC") + pd.Timedelta(weeks=w), "home_id": h, "away_id": a,
                    "home_pts": hp, "away_pts": ap, "neutral": bool(n and n[0])})
    return pd.DataFrame(out)


def test_elo_is_zero_sum_and_rewards_winners():
    g = games([(2025, 1, "A", "B", 31, 10), (2025, 2, "B", "C", 20, 17), (2025, 3, "C", "A", 24, 21)])
    pre, R = ratings.elo(g)
    assert abs(sum(R.values()) - 3 * 1505.0) < 1e-6                                 # points only change hands
    assert list(pre["elo_h"])[0] == 1505.0 and list(pre["elo_a"])[0] == 1505.0     # everyone starts average
    _, Rb = ratings.elo(games([(2025, 1, "A", "B", 45, 3)]))
    _, Rs = ratings.elo(games([(2025, 1, "A", "B", 17, 14)]))
    assert Rb["A"] > Rs["A"] > 1505.0 > Rs["B"] > Rb["B"]                             # margin matters


def test_elo_home_edge_and_season_reversion():
    _, home = ratings.elo(games([(2025, 1, "A", "B", 24, 21)]))
    _, neutral = ratings.elo(games([(2025, 1, "A", "B", 24, 21, True)]))
    assert neutral["A"] > home["A"]          # winning at home was expected more, so it earns less
    g = games([(2025, 1, "A", "B", 40, 0), (2026, 1, "C", "D", 20, 17)])
    _, R = ratings.elo(g)
    gap_2025 = R["A"] - 1505.0
    rolled = ratings.elo_now({"A": R["A"]}, season_rolled=True)
    assert abs((rolled["A"] - 1505.0) - gap_2025 * (1 - ratings.ELO_REVERT)) < 1e-9
    assert ratings.elo_now({"A": R["A"]}, season_rolled=False)["A"] == R["A"]


def test_kalman_tracks_margin_and_widens_between_seasons():
    g = games([(2025, w, "A", "B", 30, 10) for w in range(1, 9)])
    pre, S = ratings.kalman(g)
    assert S["M"]["A"] > 5 and abs(S["M"]["A"] + S["M"]["B"]) < 1e-9                 # symmetric, A clearly better
    assert list(pre["kal_sd_h"])[-1] < list(pre["kal_sd_h"])[0]                         # more games, less doubt
    g2 = pd.concat([g, games([(2026, 1, "A", "B", 20, 20)])], ignore_index=True)
    g2["event_id"] = [str(i) for i in range(len(g2))]
    pre2, _ = ratings.kalman(g2)
    first_next, P = pre2.iloc[-1], ratings.KAL
    assert abs(first_next["kal_h"] - S["M"]["A"] * P["carry"]) < 1e-9                    # carried part of the way back
    assert abs(first_next["kal_sd_h"] ** 2 - (S["V"]["A"] * P["carry"] ** 2 + P["season_sd"] ** 2)) < 1e-9


def test_decay_halves_every_four_weeks():
    w = ratings.decay([10, 6, 2], 10)
    assert np.allclose(w, [1.0, 0.5, 0.25])


def test_fcs_teams_shrink_toward_their_own_average():
    # FBS teams A-D score 35 on each other; FCS teams X-Z score 14 on FBS teams and 24 on each other. Z has one game.
    rows = []
    def add(t, o, pts):
        rows.append({"event_id": str(len(rows)), "team": t, "opp": o, "home": 0, "pts": pts, "fcs": t in "XYZ",
                     "opp_fcs": o in "XYZ"})
    for t in "ABCD":
        for o in "ABCD":
            if t != o:
                add(t, o, 35)
    for t, o in (("X", "A"), ("Y", "B"), ("X", "C"), ("Y", "D")):
        add(t, o, 14)
        add(o, t, 56)
    add("X", "Y", 24), add("Y", "X", 24), add("Z", "X", 24), add("X", "Z", 24)
    tg = pd.DataFrame(rows)
    teams = list("ABCDXYZ")
    off, _, _, _ = ratings._ridge(tg, teams, "pts", None, 2.5)
    off_flat, _, _, _ = ratings._ridge(tg.drop(columns=["fcs", "opp_fcs"]), teams, "pts", None, 2.5)
    assert off["Z"] < off_flat["Z"] - 3            # one game: pulled to the FCS average, not the FBS one
    assert off["Z"] < 0.5 * (off["X"] + off["Y"]) + 3
    fbs = tg[~tg["fcs"] & ~tg["opp_fcs"]]           # no FCS rows: same as no flags
    a, _, _, _ = ratings._ridge(fbs, teams, "pts", None, 2.5)
    b, _, _, _ = ratings._ridge(fbs.drop(columns=["fcs", "opp_fcs"]), teams, "pts", None, 2.5)
    assert all(abs(a[t] - b[t]) < 1e-9 for t in teams)
