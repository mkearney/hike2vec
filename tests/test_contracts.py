"""Contracts on the Players table: pay matched to players, worth priced within each position group."""
import numpy as np
import pandas as pd

from hike2vec import contracts


def _tab():
    rows = []
    for i in range(20):   # quarterbacks: contribution rises with i
        rows.append({"athlete_id": f"q{i}", "team": "Bills", "pos": "QB", "g": 10, "db_imp": i / 4})
    for i in range(20):
        rows.append({"athlete_id": f"w{i}", "team": "Jets", "pos": "WR", "g": 10, "tgt_imp": i / 10})
    rows.append({"athlete_id": "ol", "team": "Jets", "pos": "OT", "g": 10})
    rows.append({"athlete_id": "gone", "team": "Jets", "pos": "WR", "g": 10, "tgt_imp": 1.0})
    return pd.DataFrame(rows)


def test_worth_matches_pay_within_each_group(monkeypatch):
    k = {f"q{i}": ("Bills", 1.0 + 3 * i, 2) for i in range(20)} | {f"w{i}": ("Jets", 1.0 + i, 3) for i in range(20)}
    k |= {"ol": ("Jets", 10.0, 1), "gone": ("Bills", 5.0, 1)}   # "gone": a contract with another team, out of date
    K = pd.DataFrame([(a, *v) for a, v in k.items()], columns=["id", "cteam", "apy", "yrs"]).set_index("id")
    monkeypatch.setattr(contracts, "current", lambda season: K)
    t = contracts.attach(_tab(), 2026).set_index("athlete_id")
    for pos in ("QB", "WR"):
        g = t[t["pos"] == pos].dropna(subset=["apy"])
        assert np.isclose(g["worth"].sum(), g["apy"].sum())
        assert np.isclose(g["surplus"].sum(), 0.0)
    assert t.loc["q19", "worth"] > t.loc["q1", "worth"]
    assert np.isnan(t.loc["ol", "worth"]) and t.loc["ol", "apy"] == 10.0   # no rating: pay, no worth
    assert np.isnan(t.loc["gone", "apy"])


def test_missed_games_lower_worth(monkeypatch):
    tab = _tab()
    tab.loc[tab["athlete_id"] == "q10", "g"] = 2
    k = {f"q{i}": ("Bills", 1.0 + i, 2) for i in range(20)}
    K = pd.DataFrame([(a, *v) for a, v in k.items()], columns=["id", "cteam", "apy", "yrs"]).set_index("id")
    monkeypatch.setattr(contracts, "current", lambda season: K)
    t = contracts.attach(tab, 2026).set_index("athlete_id")
    assert t.loc["q10", "worth"] < t.loc["q9", "worth"]
