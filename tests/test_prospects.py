"""The prospect table and its models, on a made-up college league: nothing later changes a past season's inputs, a stat
nobody kept is blank, a career counts from the draft, and a draft's chances add up."""
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from hike2vec import draft, parse, prospects
from hike2vec.config import FIRST_SEASON

NOW = FIRST_SEASON + 4
TEAMS = [str(t) for t in range(1, 7)]                       # 5 and 6 are FCS
SPOTS = {"QB": 1, "RB": 2, "WR": 3, "DL": 5, "LB": 5, "DB": 6}
LISTED = NOW                                                # the first season the box scores list every defender


def league(rng):
    """Five seasons of ten games a team, with players who stay three years. The box scores list every defender only in the last
    season. Before that they name two a team, and the rest are on the stat pages, which have no passes defensed in the first
    two seasons and nothing at all for team 6."""
    G, box, pages, plays, people = [], [], [], [], {}
    for s in range(FIRST_SEASON, NOW + 1):
        roster = {t: [(f"{t}{p}{k}c{(s - FIRST_SEASON + k) // 3}", p, k) for p, n in SPOTS.items() for k in range(n)] for t in TEAMS}
        people |= {i: p for t in TEAMS for i, p, _ in roster[t]}
        for w in range(10):
            order = rng.permutation(TEAMS)
            for h, a in zip(order[::2], order[1::2]):
                e = f"{s}{w:02d}{h}"
                G.append({"event_id": e, "season": s, "home_id": h, "away_id": a})
                for t, o in ((h, a), (a, h)):
                    for i, p, k in roster[t]:
                        r = {"season": s, "event_id": e, "athlete_id": i, "name": f"Player {i}", "team_id": t, "cats": "offense"}
                        if p in ("DL", "LB", "DB"):
                            if s < LISTED and (p != "DB" or k > 1 or w):       # two defensive backs, in the first game
                                continue
                            r |= {"cats": "defensive", "tackles": float(rng.integers(2, 9)), "sacks": float(rng.integers(0, 2)),
                                  "pd": float(rng.integers(0, 2)), "ints": float(rng.integers(0, 2))}
                        elif p == "QB":
                            r |= {"pass_att": 30.0, "pass_yds": float(rng.integers(150, 350)), "pass_td": float(rng.integers(0, 4)), "pass_int": 1.0}
                            plays += [{"event_id": e, "season": s, "off": t, "def": o, "kind": "pass", "passer_id": i, "target_id": f"{t}WR{j % 3}c{(s - FIRST_SEASON + j % 3) // 3}",
                                       "epa": rng.normal(0.1 * k, 1.2)} for j in range(12)]
                        elif p == "RB":
                            r |= {"rush_att": 12.0, "rush_yds": float(rng.integers(20, 120))}
                            plays += [{"event_id": e, "season": s, "off": t, "def": o, "kind": "rush", "rusher_id": i, "epa": rng.normal(0, 1)} for _ in range(6)]
                        else:
                            r |= {"rec": 4.0, "rec_yds": float(rng.integers(10, 110)), "rec_td": float(rng.integers(0, 2))}
                        box.append(r)
        pages += [{"season": s, "athlete_id": i, "name": f"Player {i}", "team_id": t, "stat_pos": p, "tackles": 0.0 if t == "6" else float(rng.integers(30, 90)),
                   "sacks": 0.0 if t == "6" else float(rng.integers(0, 9)), "pd": 0.0 if t == "6" or s < FIRST_SEASON + 2 else float(rng.integers(1, 9)),
                   "ints": 0.0 if t == "6" else float(rng.integers(0, 4))} for t in TEAMS for i, p, _ in roster[t] if p in ("DL", "LB", "DB")]
    P = pd.DataFrame(plays).assign(complete=True, interception=False, sack=False, kneel=False, spike=False, no_play=False, success=1.0)
    picks = [{"year": s + 1, "athlete_id": f"{t}{p}0c{(s - FIRST_SEASON) // 3}", "overall": float(n + 1), "round": 1.0} for s in range(FIRST_SEASON, NOW + 1)
             for n, (t, p) in enumerate((t, p) for t in TEAMS[:3] for p in ("QB", "WR", "DL")) if (s - FIRST_SEASON) % 3 == 2]
    ids = sorted(people)
    return {"G": pd.DataFrame(G), "P": P, "box": pd.DataFrame(box), "pages": pd.DataFrame(pages).assign(solo=np.nan, tfl=np.nan, ff=0.0),
            "finals": pd.DataFrame([{"season": s, "team": t, **{c: rng.normal() for c in ("pts_o", "pts_d", "pass_d", "rush_d")}} for s in range(FIRST_SEASON, NOW + 1) for t in TEAMS]),
            "drafts": pd.DataFrame(picks).assign(nfl_id=lambda d: "n" + d["athlete_id"], pos="", espn_ovr=5.0, espn_grade=90.0),
            "nfl": pd.DataFrame([{"nfl_id": f"n{i}", "season": s, "g": 12} for i in ids for s in range(FIRST_SEASON + 1, NOW + 1)]),
            "bios": pd.DataFrame({"athlete_id": ids, "listed": NOW - 2, "pos": [people[i] for i in ids], "ht": 74.0, "wt": [200.0 + 3 * (n % 12) for n in range(len(ids))],
                                  "exp_years": 3.0, "pro_id": None}),
            "recruits": pd.DataFrame({"class": FIRST_SEASON + 1, "athlete_id": ids[::2], "rec_name": [f"Player {i}" for i in ids[::2]], "rec_pos": [people[i] for i in ids[::2]],
                                      "rec_grade": 80.0})}


def table(w):
    st = {"S_now": NOW, "mode": "publish", "G": w["G"], "P": w["P"], "finals": w["finals"], "snap_now": w["finals"][w["finals"]["season"] == NOW].drop(columns="season"),
          "members": {s: {t: {"conf": "SEC" if t in "12" else "Other", "level": "FCS" if t in "56" else "FBS"} for t in TEAMS} for s in range(FIRST_SEASON, NOW + 1)}}
    with (patch.object(parse, "load", lambda kind, seasons: w["box"].copy()), patch.object(draft, "defense", lambda s, **k: w["pages"].copy()),
          patch.object(draft, "drafts", lambda y, **k: w["drafts"].copy()), patch.object(draft, "recruits", lambda y, **k: w["recruits"].copy()),
          patch.object(draft, "bios", lambda ids, *a, **k: w["bios"].copy()), patch.object(prospects, "nfl_games", lambda: w["nfl"].copy())):
        return prospects.build_table(st).set_index(["athlete_id", "season"]).sort_index()


@pytest.fixture(scope="module")
def world():
    return league(np.random.default_rng(0))


@pytest.fixture(scope="module")
def T(world):
    return table(world)


def test_scrambling_the_future_changes_no_earlier_input(world, T):
    rng, cut, w = np.random.default_rng(1), NOW - 2, dict(world)
    for k in ("box", "pages", "finals", "P", "nfl"):
        d = w[k].copy()
        later = (d["season"] > cut).to_numpy()
        for c in d.columns.difference(["season", "event_id", "team_id", "team", "off", "def", "athlete_id", "nfl_id", "name", "passer_id", "rusher_id", "target_id"]):
            if pd.api.types.is_float_dtype(d[c]):
                d.loc[later, c] = rng.permutation(d.loc[later, c].to_numpy())
        w[k] = d
    picks = w["drafts"].copy()                                      # the draft right after that season is the answer, so it's scrambled too
    picks.loc[picks["year"] > cut, "athlete_id"] = [f"4LB{k % 5}c1" for k in range((picks["year"] > cut).sum())]
    new = w["bios"].assign(listed=NOW, pos="QB", wt=300.0)           # and everyone is listed at another size and position later
    w["drafts"], w["bios"] = picks.drop_duplicates(["year", "athlete_id"]), pd.concat([w["bios"], new])
    F = [*prospects.FEATURES, "eligible"]
    a, b = T[F].astype(float), table(w)[F].astype(float)
    past = a.index.get_level_values("season") <= cut
    assert past.sum() > 200
    pd.testing.assert_frame_equal(a[past], b.loc[a.index[past]], check_exact=False, atol=1e-9, rtol=0)
    after = a.index[a.index.get_level_values("season") == NOW]
    moved = [c for c in F if not np.allclose(a.loc[after, c], b.reindex(after)[c], equal_nan=True)]
    for c in ("rec_yds_g", "tackles_g", "sh_main", "team_net", "best_imp", "wt", "pos_QB", "car_sacks"):      # the test can see a change when there is one
        assert c in moved


def test_a_stat_nobody_kept_is_blank_not_zero(T):
    s, d = T.index.get_level_values("season"), T[T["grp"].isin(["DL", "LB", "DB"])]
    assert T.loc[s < FIRST_SEASON + 2, ["pd_g", "sh_pd"]].isna().all().all()                 # no passes defensed on the pages yet
    assert d.loc[(slice(None), FIRST_SEASON + 2), "pd_g"].groupby(d["team_id"]).max().drop("6", errors="ignore").gt(0).all()
    early = T[(T["team_id"] == "6") & (s < LISTED)]
    assert early[["tackles_g", "sacks_g", "sh_tackles"]].isna().all().all()                  # this team's defense wasn't kept at all
    assert T.loc[(T["team_id"] == "6") & (s == LISTED) & T["grp"].eq("LB"), "tackles_g"].gt(0).all()


def test_defenders_the_box_scores_leave_out_still_have_a_season(T):
    s = T.index.get_level_values("season")
    x = T[(s == LISTED - 1) & T["grp"].isin(["DL", "LB", "DB"]) & (T["team_id"] != "6")]
    assert len(x) == 16 * 5 and x["g"].isna().all()                                         # all of them, though the box scores name two a team
    assert np.allclose(x["tackles_g"], x["tackles"] / 10)                                    # over the team's ten games
    now = T[(s == LISTED) & T["grp"].eq("LB")]
    assert (now["g"] == 10).all() and (now["g_share"] == 1).all()


def test_no_input_gives_away_who_turned_pro(T):
    assert not {"age", "dob", "cls", "pro", "exp_years", "espn_ovr", "espn_grade", "nfl_g", "pick_now"} & set(prospects.FEATURES)
    assert (T["wt"] % 5 == 0).all() and (T["wt_listed"] % 5 != 0).any()                     # colleges round to five pounds, the NFL doesn't


def test_careers_count_from_the_draft():
    who = pd.DataFrame({"athlete_id": ["sat out", "undrafted", "too soon", "never"], "nfl_id": ["1", "2", "3", "4"], "start": [2021, 2020, 2023, 2015]})
    games = pd.DataFrame([(i, s, 10) for i, first in (("1", 2021), ("2", 2020), ("3", 2023)) for s in range(first, 2026)], columns=["nfl_id", "season", "g"])
    c = prospects.nfl_careers(who, games).set_index("athlete_id")
    assert c["nfl_g"].to_dict() == {"sat out": 40, "undrafted": 40, "too soon": 30, "never": 0}
    assert c["mature"].to_dict() == {"sat out": True, "undrafted": True, "too soon": False, "never": True}


def test_a_past_season_gets_the_bio_from_then():
    P = pd.DataFrame({"athlete_id": ["1", "1", "1", "2", "3"], "season": [2025, 2026, 2028, 2026, 2026]}, index=[9, 3, 5, 7, 1])
    B = pd.DataFrame({"athlete_id": ["1", "1", "2"], "listed": [2026, 2027, 2027], "pos": ["WR", "CB", "QB"], "wt": [180.0, 190.0, 220.0]})
    x = draft.as_listed(P, B, ["pos", "wt"])
    assert x.index.tolist() == P.index.tolist() and x["pos"].iloc[:4].tolist() == ["WR", "WR", "CB", "QB"]
    assert x["wt"].iloc[:4].tolist() == [180, 180, 190, 220] and x.iloc[4].isna().all()


def test_an_espn_outage_leaves_the_saved_copy(monkeypatch, tmp_path):
    def down(url, **k):
        raise RuntimeError("HTTP 503")
    monkeypatch.setattr(draft, "HIST", tmp_path / "history")
    monkeypatch.setattr(draft, "REC_DIR", tmp_path / "recruits")
    monkeypatch.setattr(draft, "get_json", down)
    for y in (2025, 2026):
        draft._keep("recruits", y, pd.DataFrame({"class": [y], "athlete_id": ["1"], "rec_name": ["A Player"]}))
    assert draft.recruits(range(2025, 2027), refresh_last=True)["class"].tolist() == [2025, 2026]
    with pytest.raises(RuntimeError):                                        # nothing saved for this one
        draft.recruits(range(2025, 2028), refresh_last=True)


def test_a_drafts_chances_add_up():
    rng = np.random.default_rng(0)
    p, s = rng.uniform(0.001, 0.3, 3000), np.repeat([2024, 2025, 2026], 1000)
    p[::7] = 0                                                                              # can't be drafted yet
    q = prospects._hold_total(p, s, 60)
    for y in (2024, 2025, 2026):
        assert q[s == y].sum() == pytest.approx(60)
        assert (np.argsort(q[s == y], kind="stable") == np.argsort(p[s == y], kind="stable")).all()
    assert (q[::7] == 0).all() and np.array_equal(prospects._hold_total(p[:50], s[:50], 60), p[:50])


def test_pick_chances_match_a_real_drafts_shape():
    # among 262 drafted players whose picks can't be told apart, each pick is as likely as any other
    z = prospects._pick_score(prospects.PICKS)
    assert abs(z.mean()) < 1e-9 and abs(z.std() - 1) < 0.02
    m = prospects.DraftModel()
    m.cols, m.total, m.sd = ["x"], None, 1.0
    m.c = type("C", (), {"predict": lambda self, D: np.ones(len(D))})()
    m.r = type("R", (), {"predict": lambda self, D: np.zeros(len(D))})()
    o = m.predict(pd.DataFrame({"x": [0.0]})).iloc[0]
    assert o["p10"] == pytest.approx(10 / 262, abs=1e-3) and o["p100"] == pytest.approx(100 / 262, abs=1e-3) and o["p300"] == 1
    assert o["draft_value"] == pytest.approx((1 / prospects.PICKS).sum(), rel=0.02)


def test_expected_games_stay_inside_a_career():
    rng = np.random.default_rng(3)
    D = pd.DataFrame({c: rng.normal(size=1500) for c in prospects.FEATURES})
    good = D["team_net"] + D["sh_main"]
    D["nfl_g_now"] = np.where(good > 1.5, 60.0, 0.0)
    D["success"] = D["nfl_g_now"] >= prospects.SUCCESS_G
    o = prospects.SuccessModel().fit(D).predict(D)
    assert o["exp_g"].between(0, 68).all() and o["p_success"].between(0, 1).all()
    assert o.loc[good > 2.5, "exp_g"].mean() > 40 and o.loc[good < 0, "exp_g"].mean() < 3
