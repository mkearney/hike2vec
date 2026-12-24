"""Inputs added 2026-12-07: college recruiting talent, NFL healthy roster value, and NFL final-week seed locks."""
import numpy as np
import pandas as pd

from hike2vec import features, model, playoffs, roster, talent


def test_talent_counts_top_recruits_over_four_classes(monkeypatch):
    def fake(year, refresh=False):
        # team A signs the best recruit each year, team B the second best; a third recruit has no school
        return pd.DataFrame({"cls": year, "rid": ["1", "2", "3"], "grade": [90, 80, 85], "pos": "QB",
                             "team_id": ["A", "B", None], "status": "Signed"})
    monkeypatch.setattr(talent, "signings", fake)
    monkeypatch.setattr(talent, "TOP", 2)          # cutoff: the 2nd best recruit with a school (80)
    t = talent.table(range(2012, 2014)).set_index(["season", "team"])["talent"]
    assert t[(2013, "A")] == 4 * (90 - 80 + 1)
    assert t[(2013, "B")] == 4 * 1


def test_talent_inputs_shrink_with_the_week():
    t = pd.DataFrame({"a_talent": [500.0, 500.0], "b_talent": [300.0, 300.0], "wk": [1, 4]})
    d, d_wk = talent.lin_cols(t)
    assert np.allclose(d, [2.0, 2.0]) and np.allclose(d_wk, [2.0, 0.5])


def test_extensions_count_from_the_next_season(monkeypatch, tmp_path):
    hist = [{"year_signed": 2020.0, "yrs": 4.0, "apy": 10.0, "contract_type": "Drafted"},
            {"year_signed": 2022.0, "yrs": 4.0, "apy": 40.0, "contract_type": "Extension"},
            {"year_signed": 2018.0, "yrs": 2.0, "apy": 5.0, "contract_type": "UFA"}]
    path = tmp_path / "c.parquet"
    pd.DataFrame({"gsis_id": ["00-1", "00-2"], "contract_history": [hist[:2], hist[2:]]}).to_parquet(path)
    monkeypatch.setattr(roster, "_file", lambda *a, **k: str(path))
    sh = roster.shares().set_index(["gsis_id", "season"])["share"]
    assert abs(sh[("00-1", 2022)] - 10.0 / roster.CAP[2020]) < 1e-12     # extension signed in 2022: not yet
    assert abs(sh[("00-1", 2023)] - 40.0 / roster.CAP[2022]) < 1e-12
    assert abs(sh[("00-2", 2018)] - 5.0 / roster.CAP[2018]) < 1e-12     # a free agent counts the year he signs


def test_the_season_an_extension_is_signed_uses_the_contract_before_it(monkeypatch, tmp_path):
    # the file ends the rookie deal in 2022, and the extension signed in 2023 starts counting in 2024
    hist = [{"year_signed": 2019.0, "yrs": 4.0, "apy": 8.0, "contract_type": "Drafted"},
            {"year_signed": 2023.0, "yrs": 5.0, "apy": 34.0, "contract_type": "Extension"}]
    path = tmp_path / "c.parquet"
    pd.DataFrame({"gsis_id": ["00-1", "00-2"], "contract_history": [hist, hist[:1]]}).to_parquet(path)
    monkeypatch.setattr(roster, "_file", lambda *a, **k: str(path))
    sh = roster.shares().set_index(["gsis_id", "season"])["share"]
    assert [round(sh[("00-1", s)], 6) for s in (2022, 2023, 2024)] == [round(x, 6) for x in (8 / roster.CAP[2019], 8 / roster.CAP[2019], 34 / roster.CAP[2023])]
    assert ("00-2", 2023) in sh and ("00-2", 2024) not in sh and sh.index.is_unique       # one season past the end, no more


def test_a_list_too_long_to_be_a_roster_gets_no_value(monkeypatch, tmp_path):
    R = pd.concat([pd.DataFrame({"season": 2016, "team": t, "week": 1, "status": "ACT", "gsis_id": [f"{t}{i}" for i in range(n)], "position": "WR"})
                   for t, n in (("IND", 94), ("DET", 53))])
    R.to_parquet(tmp_path / "roster_weekly_2016.parquet")
    R[["team", "week", "gsis_id", "position"]].head(0).assign(report_status="Out").to_parquet(tmp_path / "injuries_2016.parquet")
    monkeypatch.setattr(roster, "_file", lambda tag, name, fresh: str(tmp_path / name))
    v = roster.season_values(2016, pd.DataFrame({"gsis_id": ["DET0"], "season": [2016], "share": [0.1]}))
    assert v["abbr"].tolist() == ["DET"] and abs(v["roster"].iloc[0] - (0.1 + 29 * roster.MIN_SHARE)) < 1e-12


def test_the_network_needs_a_real_gain_to_get_a_share():
    rng = np.random.default_rng(0)
    m = rng.normal(0, 13, 4000)
    lin = 0.4 * m + rng.normal(0, 5, 4000)
    bt = pd.DataFrame({"margin": m, "linear": lin, "net": lin + 1e-4 * m})
    assert model.choose_weight(bt, 12.0) == 0.0                                    # better by a hair
    assert model.choose_weight(bt.assign(net=lin + 0.3 * m), 12.0) > 0.5           # better by a lot


def _season(rng):
    """A 16-game season in which team 2 (AFC East) wins every game and the rest are coin flips."""
    rows = []
    teams = playoffs.TEAMS
    for wk in range(16):
        order = list(rng.permutation(teams))
        for h, a in zip(order[::2], order[1::2]):
            res = 1 if h == "2" else -1 if a == "2" else rng.choice([-1, 1])
            rows.append({"home_id": h, "away_id": a, "margin": 7 * res, "week": wk + 1})
    return pd.DataFrame(rows)


def test_a_runaway_one_seed_is_locked():
    rng = np.random.default_rng(1)
    s = _season(rng)
    done, final = s[s["week"] < 16], s[s["week"] == 16]
    locked = playoffs.locked_seeds(done, final, 2019)
    assert "2" in locked
    assert len(locked) < 8


def test_final_week_locks_wait_for_every_earlier_game():
    rng = np.random.default_rng(1)
    s = _season(rng).assign(season=2019, stype=2)
    s["event_id"] = [str(i) for i in range(len(s))]
    s["home_pts"], s["away_pts"] = 20 + s["margin"].clip(lower=0), 20 - s["margin"].clip(upper=0)
    L = playoffs.final_week_locks(s)
    assert set(L["event_id"]) == set(s.loc[s["week"] == 16, "event_id"])
    s.loc[0, ["home_pts", "away_pts"]] = np.nan                # a week 1 game not played yet: no flags
    assert playoffs.final_week_locks(s).empty


def _table(n, rng, extra=True):
    t = pd.DataFrame({f"{s}_{c}": rng.normal(size=n) for s in "ab" for c in features.TEAM_FEATS})
    t["home"], t["playoff"], t["wk"] = 1.0, 0.0, rng.integers(1, 18, n).astype(float)
    if not extra:
        t = t.drop(columns=[c for c in t if c.endswith(("_roster", "_locked"))])
    else:
        t["a_locked"], t["b_locked"] = (rng.random(n) < 0.05).astype(float), 0.0
    t["margin"] = 3 * (t["a_roster"] - t["b_roster"]) if extra else 0.0
    t["margin"] = t["margin"] + rng.normal(size=n)
    return t


def test_linear_uses_roster_and_locks_and_tolerates_tables_without_them():
    rng = np.random.default_rng(0)
    m = model.Linear().fit(_table(800, rng))
    assert m.ros and m.lock
    assert m.coef[-2] > 1.5                                   # the roster gap is picked up
    p = m.predict(_table(5, rng, extra=False))               # made-up games without the columns: zeros
    assert np.isfinite(p).all()
