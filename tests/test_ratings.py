"""Rating engines (NFL settings): Elo and the Kalman ratings move the right way and reset between seasons, a result
also moves a team's past opponents, and the adjusted ratings' recency weights halve every four weeks."""
import numpy as np
import pandas as pd
import pytest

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


def test_season_elo_starts_over_every_season():
    from hike2vec import features, pipeline
    prior = {"C": {2025: -25.0, 2026: 0.0}}                    # C moved up from FCS for 2026
    g = games([(2025, 1, "A", "B", 40, 0), (2025, 2, "C", "A", 3, 30), (2026, 1, "A", "C", 20, 17), (2026, 2, "B", "A", 7, 24)])
    pre, S = ratings.season_elo(g, prior)
    assert pre["a"].iloc[1] > 0 and pre["h"].iloc[1] == -25.0
    assert pre[["h", "a"]].iloc[2].tolist() == [0.0, 0.0]      # last season's wins are gone, and C starts as an FBS team
    assert pre["a"].iloc[3] > 0 == pre["h"].iloc[3]            # one 2026 game in, only A's has moved
    snap = pd.DataFrame({"team": ["A", "D"], "gp": 0, **{c: 0.0 for c in features.CUR}})
    finals = snap.assign(season=2025)
    kal = ratings.kalman(g, prior=prior)[1]
    form = {**{k: kal for k in ("play", "scoring", "pace")}, "elo_season": S}
    now = lambda s: pipeline.team_states(snap, finals, s, {}, kal, {}, 1, ["A", "D"], form=form).set_index("team")["elo_season"]  # noqa: E731
    assert now(2026)["A"] == S["now"]["A"] > 0 == now(2026)["D"]
    assert now(2027).tolist() == [0.0, 0.0]                    # before next season's first game, everyone's back to the start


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


def test_a_result_also_moves_past_opponents():
    first = [(2025, 1, "A", "B", 24, 20), (2025, 1, "C", "D", 24, 20)]
    after = lambda rows: ratings.kalman(games(first + rows))[1]["M"]  # noqa: E731
    base, good, bad = after([]), after([(2025, 2, "B", "E", 45, 3)]), after([(2025, 2, "B", "E", 3, 45)])
    assert good["A"] > base["A"] > bad["A"]                     # A beat B, so B's later results say something about A
    assert good["C"] == base["C"] == bad["C"]                   # C and D never met anyone from that game


def test_a_days_games_are_rated_from_the_day_before():
    # two games by the same team on one date can't happen, but a feed's order within a day means nothing
    g = games([(2025, 1, "A", "B", 40, 0), (2025, 2, "A", "C", 20, 17), (2025, 2, "B", "D", 45, 3)])
    pre, _ = ratings.kalman(g)
    flip, _ = ratings.kalman(g.iloc[[0, 2, 1]])
    cols = ["kal_h", "kal_a", "kal_sd_h", "kal_sd_a"]
    a, b = pre.set_index("event_id")[cols], flip.set_index("event_id")[cols]
    assert np.allclose(a, b.loc[a.index])


def test_latest_is_what_the_next_game_would_see():
    g = games([(2025, 1, "A", "B", 31, 10), (2025, 3, "B", "C", 20, 17), (2025, 6, "A", "C", 20, 20),
               (2026, 1, "B", "A", 20, 20)])
    for n, (season, wk) in ((2, (2025, 6)), (3, (2026, 1))):
        _, S = ratings.kalman(g.iloc[:n])
        nxt = ratings.kalman(g.iloc[:n + 1])[0].iloc[-1]
        h, a = g.iloc[n][["home_id", "away_id"]]
        assert ratings.latest(S, h, season, wk) == pytest.approx((nxt["kal_h"], nxt["kal_sd_h"]))
        assert ratings.latest(S, a, season, wk) == pytest.approx((nxt["kal_a"], nxt["kal_sd_a"]))
    assert ratings.latest(S, "new team", 2026, 1) == (0.0, ratings.KAL["init_sd"])


def test_scoring_and_pace_rate_a_sum():
    # A's games run high whoever wins; a game without a play count leaves pace alone
    g = games([(2024, 1, "C", "D", 20, 20)] + [(2025, w, "A", o, 30, 30) for w, o in ((1, "B"), (2, "C"), (3, "D"))])
    gr = pd.DataFrame({"event_id": g["event_id"], "play": 0.0, "plays": [120.0, 150.0, np.nan, 150.0]})
    r = ratings.from_plays(g, gr)
    assert r["scoring"][1]["M"]["A"] > r["scoring"][1]["M"]["B"] > 0
    assert r["pace"][1]["M"]["A"] > r["pace"][1]["M"]["B"] > 0 and r["pace"][1]["M"]["C"] < r["pace"][1]["M"]["B"]
    assert all(v == 0 for v in r["play"][1]["M"].values())
    pre = r["scoring"][0].set_index("event_id")
    assert pre.loc["1", ["h", "a"]].tolist() == [0, 0] and pre.loc["2", "h"] > 0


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


def fcs_games(rows):
    """rows: (week, team, opp, team is FCS, opp is FCS, points, EPA per play or None, plays)"""
    return pd.DataFrame([{"event_id": str(i), "season": 2025, "wk": w, "team": t, "opp": o, "fcs": f, "opp_fcs": g, "home": 0,
                          "pts": p, "epa": e, "pass": e, "rush": e, "sr": e, "n": n, "n_pass": n} for i, (w, t, o, f, g, p, e, n) in enumerate(rows)])


def test_an_fcs_team_without_plays_or_games_is_rated_an_average_fcs_team():
    rows = []
    for w in range(1, 7):       # B1 to B3 are FBS, F1 to F4 FCS. F4's games have no play-by-play
        for f in ("F1", "F2", "F3"):
            rows += [(w, "B1", f, False, True, 45, 0.3, 70), (w, f, "B1", True, False, 7, -0.3, 60)]
        rows += [(w, "B2", "B3", False, False, 28, 0.0, 65), (w, "B3", "B2", False, False, 28, 0.0, 65),
                 (w, "F4", "F1", True, True, 21, None, np.nan), (w, "F1", "F4", True, True, 21, None, np.nan)]
    tg, teams = fcs_games(rows), ["B1", "B2", "B3", "F1", "F2", "F3", "F4", "F5"]
    r = ratings.solve(tg, teams, low={"F1", "F2", "F3", "F4", "F5"}).set_index("team")
    others = r.loc[["F1", "F2", "F3"], "epa_o"].mean()
    assert others < -0.2
    assert abs(r.loc["F4", "epa_o"] - others) < 0.05 and abs(r.loc["F5", "epa_o"] - others) < 0.05      # F5 hasn't played
    assert abs(r.loc["F5", "pts_o"] - r.loc[["F1", "F2", "F3"], "pts_o"].mean()) < 6


def test_a_team_with_no_last_season_gets_its_levels_average():
    cols = [f"{x}_{k}" for x in ratings.STATS for k in "od"]
    finals = pd.DataFrame([{"season": 2020, "team": t, "gp": 9, **dict.fromkeys(cols, v)} for t, v in (("B1", 1.0), ("B2", 3.0), ("F1", -10.0), ("F2", -20.0))])
    lv = lambda *t: {x: {"level": "FBS" if x[0] == "B" else "FCS"} for x in t}  # noqa: E731
    out = ratings.fill_finals(finals, {2020: lv("B1", "B2", "F1", "F2"), 2021: lv("B1", "B2", "B3", "F1", "F3")}).set_index("team")
    assert (out.loc["B3", cols] == 2.0).all() and (out.loc["F3", cols] == -15.0).all() and out.loc["F3", "gp"] == 0
    assert len(out) == 6 and (out.loc["F2", cols] == -20.0).all()


def test_a_broken_play_list_has_no_epa():
    g = games([(2025, 1, "A", "B", 28, 0)])
    plays = pd.DataFrame({"event_id": "0", "off": ["A"] * 4 + ["B"] * 60, "kind": "pass", "epa": [4.0] * 4 + [0.1] * 60, "success": 1.0,
                          "kneel": False, "spike": False, "no_play": False})
    tg = ratings.team_games(g, plays).set_index("team")
    assert np.isnan(tg.loc["A", "epa"]) and abs(tg.loc["B", "epa"] - 0.1) < 1e-9        # four touchdowns aren't an offense
