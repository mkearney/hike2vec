"""Contracts on the Players table: pay matched to players, and impact ranked against pay within each position."""
import numpy as np
import pandas as pd

from hike2vec import contracts


def _tab():
    rows = []
    for i in range(20):   # quarterbacks with a starter's workload: impact rises with i
        rows.append({"athlete_id": f"q{i}", "team": "Bills", "pos": "QB", "g": 10, "db_n": 300, "db_imp": i / 4})
    rows.append({"athlete_id": "backup", "team": "Bills", "pos": "QB", "g": 2, "db_n": 5, "db_imp": 0.3})
    rows.append({"athlete_id": "ol", "team": "Jets", "pos": "OT", "g": 10})
    rows.append({"athlete_id": "gone", "team": "Jets", "pos": "QB", "g": 10, "db_n": 300, "db_imp": 1.0})
    return pd.DataFrame(rows)


def _contracts(monkeypatch, k):
    K = pd.DataFrame([(a, *v) for a, v in k.items()], columns=["id", "cteam", "apy", "yrs"]).set_index("id")
    monkeypatch.setattr(contracts, "current", lambda season: K)


def test_scores(monkeypatch):
    k = {f"q{i}": ("Bills", 40.0 - 2 * i, 2) for i in range(20)}   # pay falls as impact rises
    k |= {"backup": ("Bills", 1.0, 1), "ol": ("Jets", 10.0, 1), "gone": ("Bills", 5.0, 1)}
    _contracts(monkeypatch, k)
    t = contracts.attach(_tab(), 2026).set_index("athlete_id")
    assert t.loc["q19", "score"] > 80 and t.loc["q0", "score"] < -80   # cheapest and best vs priciest and worst
    assert t.loc["q19", "imp_rk"] == 1 and t.loc["q0", "pay_rk"] == 1
    assert np.isnan(t.loc["backup", "score"])                           # cheap, and no regular's role yet
    assert np.isnan(t.loc["ol", "score"]) and t.loc["ol", "apy"] == 10.0   # no rating: pay only
    assert np.isnan(t.loc["gone", "apy"])                               # another team's contract: out of date


def test_paid_to_match_is_fair(monkeypatch):
    _contracts(monkeypatch, {f"q{i}": ("Bills", 1.0 + i, 2) for i in range(20)})   # pay rises with impact
    t = contracts.attach(_tab(), 2026)
    assert t["score"].abs().max() < 1e-9


def test_years_left_come_from_the_pay_by_season(monkeypatch, tmp_path):
    """An extension signed two years early runs a year longer than its own length says, a fifth-year option is only in the pay by
    season, void years pay nothing, and a deal too new for the pay by season keeps the years it was signed for."""
    pay = lambda **y: [{"year": k[1:], "cash_paid": v} for k, v in y.items()] + [{"year": "Total", "cash_paid": sum(y.values())}]  # noqa: E731
    row = lambda i, kind, ys, yrs, apy, h: {"gsis_id": i, "team": "Bills", "is_active": True, "year_signed": ys, "years": yrs, "apy": apy,  # noqa: E731
                                              "contract_history": [{"status": "Active", "year_signed": float(ys), "contract_type": kind}], "season_history": h}
    C = pd.DataFrame([row("early", "Extension", 2023, 5, 55.0, pay(y2026=30.0, y2027=50.0, y2028=52.0, y2029=60.0, y2030=0.0)),
                      row("option", "Drafted", 2022, 4, 7.8, pay(y2024=3.0, y2025=5.0, y2026=14.75)),
                      row("new", "SFA", 2026, 1, 1.2, pay(y2024=6.0, y2025=6.0)),
                      row("over", "Drafted", 2021, 4, 2.0, pay(y2024=1.0))])
    C.to_parquet(tmp_path / "c.parquet")
    monkeypatch.setattr(contracts, "_file", lambda *a, **k: str(tmp_path / "c.parquet"))
    monkeypatch.setattr(contracts, "espn_ids", lambda season: pd.DataFrame({"gsis_id": C["gsis_id"], "id": C["gsis_id"]}))
    k = contracts.current(2026)
    assert k["yrs"].to_dict() == {"early": 4, "option": 1, "new": 1}
    assert k["apy"].to_dict() == {"early": 55.0, "option": 14.75, "new": 1.2}
