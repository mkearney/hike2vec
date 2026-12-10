"""Trades tab data: cap years and dead money, pick values, draft slots, and the roster flags the model needs."""
import numpy as np
import pandas as pd

from hike2vec import trades


def _contracts():
    hist = lambda *ys: [{"year": str(y), "team": "Bills", "cap_number": c, "prorated_bonus": p} for y, c, p in ys]  # noqa: E731
    return pd.DataFrame([
        # a five-year deal signed in 2024: bonus prorated 4 a year through 2028
        {"gsis_id": "a", "team": "Bills", "is_active": True, "year_signed": 2024, "years": 5, "apy": 30.0,
         "season_history": hist((2025, 20.0, 4.0), (2026, 25.0, 4.0), (2027, 30.0, 4.0), (2028, 34.0, 4.0)) + [{"year": "Total"}],
         "contract_history": [{"status": "Active", "year_signed": 2024, "contract_type": "Veteran", "yrs": 5, "apy": 30.0}],
         "draft_year": 2015, "draft_overall": 3},
        # ended before this season: left out
        {"gsis_id": "b", "team": "Bills", "is_active": True, "year_signed": 2022, "years": 3, "apy": 5.0,
         "season_history": hist((2024, 5.0, 1.0)), "contract_history": [], "draft_year": None, "draft_overall": None},
        # an extension signed in 2025 for two years covers 2026 and 2027
        {"gsis_id": "c", "team": "Jets", "is_active": True, "year_signed": 2025, "years": 2, "apy": 12.0,
         "season_history": hist((2026, 11.0, 2.0), (2027, 13.0, 2.0)),
         "contract_history": [{"status": "Active", "year_signed": 2025, "contract_type": "Extension", "yrs": 2, "apy": 12.0}], "draft_year": None, "draft_overall": None},
    ])


def test_cap_years_and_dead_money():
    k = trades.contract_years(2026, _contracts())
    assert set(k.index) == {"a", "c"}
    a = k.loc["a"]
    assert (a["cap0"], a["pro0"], a["cap1"], a["pro1"]) == (25.0, 4.0, 30.0, 4.0)
    assert a["dead"] == 12.0          # 2026, 2027 and 2028 proration land on the cap at once
    assert a["yrs"] == 3              # 2026 through 2028
    assert k.loc["c", "yrs"] == 2     # the extension starts the year after it was signed


def test_pick_values_fall_with_the_slot():
    v = trades.pick_values(_contracts())
    assert len(v) == trades.PICKS
    assert all(x >= y for x, y in zip(v, v[1:]))
    assert v[2] > 0 and v[-1] == 0


def test_draft_slots_worst_first():
    s = trades.draft_slots([{"team": "A", "proj_w": 12, "p_sb": .2}, {"team": "B", "proj_w": 4, "p_sb": 0},
                            {"team": "C", "proj_w": 12, "p_sb": .1}])
    assert s == {"B": 1, "C": 2, "A": 3}


def test_build_flags_roster_and_contracts():
    rost = pd.DataFrame([{"team": "Bills", "id": "1", "name": "Q", "pos": "QB", "age": 28},
                         {"team": "Bills", "id": "2", "name": "W", "pos": "WR", "age": 25},
                         {"team": "Jets", "id": "3", "name": "J", "pos": "LB", "age": 30}])
    tab = pd.DataFrame([{"athlete_id": "1", "db_imp": 5.0, "rush_imp": 0.5}, {"athlete_id": "3", "def_imp": np.nan}])
    weekly = pd.DataFrame([{"team": "BUF", "week": 14, "status": "ACT", "gsis_id": "q", "espn_id": 1, "position": "QB"},
                           {"team": "BUF", "week": 14, "status": "ACT", "gsis_id": "a", "espn_id": 2, "position": "WR"},
                           {"team": "NYJ", "week": 13, "status": "ACT", "gsis_id": "c", "espn_id": 3, "position": "LB"}])
    inj = pd.DataFrame([{"team": "NYJ", "week": 13, "gsis_id": "c", "position": "LB", "report_status": "Out"}])
    d = trades.build(2026, rost, tab, [{"team": "Bills", "proj_w": 10}, {"team": "Jets", "proj_w": 5}], lambda pid: 0.05,
                     contracts=_contracts(), weekly=weekly, injuries=inj)
    rows = {r[0]: dict(zip(d["cols"], r)) for t in d["teams"].values() for r in t}
    assert rows["1"]["qb"] == 0.05 and rows["1"]["share"] is None and rows["1"]["imp"] == 5.5
    assert rows["2"]["share"] == round(30.0 / trades.CAP[2024], 5) and rows["2"]["on53"] == 1 and rows["2"]["cap0"] == 25.0
    assert rows["3"]["out"] == 1 and rows["3"]["on53"] == 1     # the Jets' latest week is 13
    assert rows["3"]["imp"] is None and rows["3"]["apy"] == 12.0
    assert d["slots"] == {"Jets": 1, "Bills": 2}
