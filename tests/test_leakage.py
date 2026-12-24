"""No input of a game may depend on that game or on anything after it. A made-up league plays two seasons, everything from
one day on is replaced with noise, and every earlier game's inputs, and that day's, have to come out exactly the same."""
import numpy as np
import pandas as pd

from hike2vec import features, grades, qb, ratings

TEAMS = [str(t) for t in (1, 2, 3, 4, 5, 6, 7, 8)]      # real ids, so travel has stadiums to measure between


def league(rng):
    """Two seasons of eight weeks: the games, their plays, and the quarterbacks' box scores. Early in the second season every
    starter moves to another team, so a team's old quarterback often plays somewhere else on the same day."""
    G, P, B = [], [], []
    for s in (2024, 2025):
        for w in range(1, 9):
            order = rng.permutation(TEAMS)
            for k in range(4):
                h, a, e = order[2 * k], order[2 * k + 1], f"{s}{w:02d}{k}"
                G.append({"event_id": e, "season": s, "week": w, "stype": 2, "round": None, "neutral": False, "city": None, "state": None,
                          "date": str(pd.Timestamp(f"{s}-09-01T17:00Z") + pd.Timedelta(weeks=w, hours=3 * (k > 1), days=-3 * (k == 0))),
                          "home_id": h, "away_id": a, "home_pts": float(rng.integers(0, 50)), "away_pts": float(rng.integers(0, 50))})
                for t in (h, a):
                    q = TEAMS[TEAMS.index(t) - (s == 2025 and w > 2)]
                    who = f"q{q}" if rng.random() < 0.8 else f"b{t}"          # the starter, or now and then a backup
                    for _ in range(40):
                        P.append({"event_id": e, "season": s, "off": t, "kind": "pass" if rng.random() < 0.6 else "rush", "passer_id": who, "rusher_id": who})
                    B.append({"event_id": e, "season": s, "athlete_id": who, "qbr": rng.uniform(0, 100), "pass_att": 24, "sacked": 2, "rush_att": 4})
    P = pd.DataFrame(P)
    n = len(P)
    P = P.assign(i=P.groupby("event_id").cumcount(), passer=P["passer_id"], rusher=P["rusher_id"], down=rng.integers(1, 4, n), half=1 + (rng.random(n) < 0.5),
                 kneel=False, spike=False, no_play=False, scramble=False, epa=rng.normal(0, 1.3, n), success=rng.integers(0, 2, n) * 1.0,
                 yds=rng.normal(5, 6, n).round(), yl100=rng.integers(1, 100, n) * 1.0, hs_c=0.0, as_c=0.0)
    P["q"] = 2 * P["half"] - 1
    P["passer_id"], P["rusher_id"] = P["passer_id"].where(P["kind"] == "pass"), P["rusher_id"].where(P["kind"] == "rush")
    return pd.DataFrame(G), P, pd.DataFrame(B)


def inputs(G, P, B):
    snaps, finals = ratings.snapshots(ratings.team_games(G, P))
    form = {k: v[0] for k, v in ratings.from_plays(G, grades.game_grades(G, P)).items()}
    form["elo_season"] = ratings.season_elo(G)[0]
    starts = qb.pregame(qb.qb_games(P, G, B), G)[0]
    sides = features.side_frame(G, snaps, finals, ratings.elo(G)[0], ratings.kalman(G)[0], starts, form=form)
    T = features.game_table(G, sides).set_index("event_id")
    return T[[f"{s}_{c}" for s in "ab" for c in features.TEAM_FEATS]].astype(float)


def test_scrambling_the_future_changes_no_earlier_input():
    rng = np.random.default_rng(0)
    G, P, B = league(rng)
    day = pd.to_datetime(G["date"]).dt.date
    cut = sorted(day[G["season"] == 2025].unique())[9]
    later = set(G.loc[day >= cut, "event_id"])
    G2, P2, B2 = G.copy(), P.copy(), B.copy()
    m = G2["event_id"].isin(later)
    G2.loc[m, ["home_pts", "away_pts"]] = rng.integers(0, 60, (m.sum(), 2)).astype(float)
    m = P2["event_id"].isin(later)
    P2.loc[m, "epa"], P2.loc[m, "success"], P2.loc[m, "yds"] = rng.normal(2, 3, m.sum()), 1.0, 30.0
    P2.loc[m, "yl100"] = 10.0
    m = B2["event_id"].isin(later)
    B2.loc[m, "qbr"] = rng.uniform(80, 100, m.sum())
    a, b = inputs(G, P, B), inputs(G2, P2, B2)
    known, after = G["event_id"][day <= cut], G["event_id"][day > cut]
    assert len(known) > 40 and len(after) > 8
    for c in a:
        pd.testing.assert_series_equal(a.loc[known, c], b.loc[known, c], check_exact=False, atol=1e-9, rtol=0)
    moved = [c for c in a if not np.allclose(a.loc[after, c], b.loc[after, c], equal_nan=True)]
    for c in ("pts_o", "epa_o", "elo", "elo_season", "kal", "play", "scoring", "qb_val"):    # the test can see a change when there is one
        assert f"a_{c}" in moved
