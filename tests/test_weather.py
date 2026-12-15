"""Weather and roofs: station records to kickoff conditions, the totals model's weather inputs, and the site's copy."""
import pickle
from types import SimpleNamespace

import numpy as np
import pandas as pd

from hike2vec import model, weather
from hike2vec.export import _weather


def obs(rows):
    d = pd.DataFrame(rows, columns=["valid", "tmpf", "sknt", "gust", "p01i", "wxcodes"])
    d["valid"] = pd.to_datetime(d["valid"], utc=True)
    return d


def test_summarize_uses_the_game_window():
    o = obs([("2024-12-01 15:00", 10.0, 30.0, 40.0, 0.0, ""),          # before the window: ignored
             ("2024-12-01 17:54", 25.0, 10.0, 21.0, 0.01, "-SN"),
             ("2024-12-01 18:54", 27.0, 12.0, None, 0.02, "-SN"),
             ("2024-12-01 19:54", 29.0, 14.0, None, None, ""),
             ("2024-12-01 23:00", 50.0, 0.0, None, 0.0, "RA")])        # after the window: ignored
    s = weather.summarize(o, pd.Timestamp("2024-12-01T18:00Z"))
    assert abs(s["temp"] - 27.0) < 1e-9
    assert abs(s["wind"] - 12.0 * 1.151) < 1e-9
    assert abs(s["gust"] - 21.0 * 1.151) < 1e-9
    assert abs(s["precip"] - 0.03) < 1e-9
    assert s["snow"] and not s["rain"]


def test_summarize_needs_reports():
    o = obs([("2024-12-01 18:54", 27.0, 12.0, None, 0.0, "")])
    assert weather.summarize(o, pd.Timestamp("2024-12-01T18:00Z")) is None


def test_features_indoors_and_thresholds():
    w = pd.DataFrame({"indoor": [True, False, False, False], "temp": [10.0, 25.0, 90.0, np.nan],
                      "wind": [30.0, 25.0, 3.0, np.nan], "rain": [1.0, 0.0, 1.0, np.nan], "snow": [1.0, 1.0, 0.0, np.nan],
                      "elev": [600.0, 5280.0, 0.0, np.nan]})
    f = weather.features(w)
    assert list(f.columns) == weather.WX
    # indoors: no weather at all, whatever the station said
    assert f.loc[0, ["out", "cold", "hot", "wind", "rain", "snow"]].abs().sum() == 0
    assert np.allclose(f.loc[1, ["out", "cold", "hot", "wind", "snow"]], [1, 2.0, 0, 2.0, 1])
    assert np.isclose(f.loc[1, "elev_k"], 5.28)
    assert np.allclose(f.loc[2, ["cold", "hot", "wind", "rain"]], [0, 1.0, 0, 1])
    # missing weather outdoors falls back to ordinary conditions
    assert f.loc[3, "cold"] == 0 and f.loc[3, "hot"] == 0 and np.isclose(f.loc[3, "rain"], weather.DEFAULT["rain"])


def test_nearest_station():
    st, elev = weather.station_for((39.744, -105.020))     # Denver
    assert st is not None and elev > 4500
    assert weather.station_for((0.0, -150.0))[0] is None       # mid-Pacific: no station within 40 miles
    assert weather.station_for((30.412, -91.184))[0] == "KBTR"  # LSU's stadium: Baton Rouge's airport
    assert weather.station_for((41.312, -105.568))[0] == "KLAR"  # Wyoming: Laramie's airport, not the mountain station


def test_college_towns_without_a_city_record(monkeypatch):
    from hike2vec import geo
    monkeypatch.setattr(geo, "_cities", lambda: {})       # the US cities table doesn't have them (and no download)
    assert geo.geocode("USAF Academy", "CO") and geo.geocode("Moon Township", "PA")


def _table(n=400, wx=True, seed=0):
    rng = np.random.default_rng(seed)
    t = pd.DataFrame({c: rng.normal(0, 3, n) for s in "ab" for c in (f"{s}_pts_o", f"{s}_pts_d", f"{s}_p_pts_o", f"{s}_p_pts_d")})
    for s in "ab":
        t[f"{s}_epa_o"] = rng.normal(0, 0.1, n)
        t[f"{s}_epa_d"] = rng.normal(0, 0.1, n)
        t[f"{s}_gp"] = rng.integers(0, 17, n).astype(float)
    t["lg_total"] = 44.0
    t["season"] = 2020
    raw = pd.DataFrame({"indoor": rng.random(n) < 0.3, "temp": rng.normal(55, 15, n), "wind": rng.gamma(3, 3, n),
                        "rain": (rng.random(n) < 0.15).astype(float), "snow": 0.0, "elev": 500.0})
    f = weather.features(raw)
    t["total"] = 44 + t["a_pts_o"] + t["b_pts_o"] - 4 * f["wind"] - 3 * f["rain"] + rng.normal(0, 5, n)
    return pd.concat([t, f], axis=1) if wx else t


def test_total_learns_wind_and_old_models_still_predict():
    t = _table()
    m = model.Total().fit(t)
    assert m.wx and m.m.coef_[6 + weather.WX.index("wind")] < -2
    # a model saved before weather was added has no wx attribute: it uses the first six inputs only
    old = model.Total().fit(t.drop(columns=weather.WX))
    del old.wx
    old = pickle.loads(pickle.dumps(old))
    assert len(old.predict(t)) == len(t)
    # the Matchups page gets six coefficients and an intercept with average conditions folded in
    e = m.export()
    assert len(e["coef"]) == 6
    assert np.isclose(e["b"], m.m.intercept_ + m.m.coef_[6:] @ t[weather.WX].mean().to_numpy())


def test_total_uses_both_quarterbacks_and_exports_them_last():
    t = _table()
    rng = np.random.default_rng(1)
    t["a_qb_val"], t["b_qb_val"] = rng.normal(0, 0.1, len(t)), rng.normal(0, 0.1, len(t))
    t["total"] += 20 * (t["a_qb_val"] + t["b_qb_val"])
    m = model.Total().fit(t)
    assert m.qb and m.m.coef_[-1] > 10
    # the Matchups page: six team-strength coefficients, then the quarterbacks; average conditions in the intercept
    e = m.export()
    assert len(e["coef"]) == 7 and np.isclose(e["coef"][-1], m.m.coef_[-1], atol=1e-5)
    avg = t.assign(**{c: t[c].mean() for c in weather.WX})
    X = model.Total._X(m, avg)
    browser = np.column_stack([X[:, :6], X[:, -1]]) @ np.array(e["coef"]) + e["b"]
    assert np.allclose(browser, m.predict(avg), atol=1e-3)
    # a model saved before the quarterbacks were added has no qb attribute and still predicts
    old = model.Total().fit(t.drop(columns=["a_qb_val", "b_qb_val"]))
    del old.qb
    assert len(pickle.loads(pickle.dumps(old)).predict(t)) == len(t) and len(old.export()["coef"]) == 6


def test_attach_adds_inputs_and_raw_conditions():
    t = pd.DataFrame({"event_id": ["1", "2", "3"]})
    gw = pd.DataFrame({"event_id": ["1", "2"], "indoor": [True, False], "elev": [600.0, 5000.0], "temp": [70.0, 20.0],
                       "wind": [0.0, 18.0], "rain": [0.0, 0.0], "snow": [0.0, 1.0], "source": ["indoor", "observed"]})
    a = weather.attach(t, gw)
    assert all(c in a for c in weather.WX + ["wx_temp", "wx_source"])
    assert a.loc[0, "out"] == 0 and a.loc[1, "out"] == 1 and a.loc[1, "snow"] == 1
    assert np.isclose(a.loc[1, "wind"], 1.3)
    assert a.loc[2, "out"] == 1            # a game with no conditions: ordinary outdoor weather


def test_site_copy():
    row = lambda **k: SimpleNamespace(**{"wx_source": None, "wx_temp": np.nan, "wx_wind": np.nan, "wx_rain": 0.0, "wx_snow": 0.0, **k})  # noqa: E731
    assert _weather(row(wx_source="indoor")) == {"in": 1}
    assert _weather(row(wx_source="normal", wx_temp=40.0)) is None
    f = _weather(row(wx_source="forecast", wx_temp=33.6, wx_wind=17.2, wx_rain=0.1, wx_snow=0.55))
    assert f == {"t": 34, "w": 17, "r": 0.1, "s": 0.55, "src": "f"}


def test_matchup_inputs():
    z = dict.fromkeys([f"{s}_{p}{c}_{k}" for s in "ab" for p in ("", "p_") for c in ("pass", "rush") for k in "od"], 0.0)
    t = pd.DataFrame([{**z, "out": 1.0, "wx_temp": 20.0, "a_clim": 25.0, "b_clim": 75.0, "wind": 2.0, "a_gp": 12.0,
                       "b_gp": 12.0, "a_pass_o": 0.2, "b_pass_d": 0.1},
                      {**z, "out": 0.0, "wx_temp": 5.0, "a_clim": 30.0, "b_clim": np.nan, "wind": 0.0, "a_gp": 12.0,
                       "b_gp": 12.0}])
    m = weather.matchup(t)
    assert list(m.columns) == weather.MATCHUP
    # 20 degrees: the home team is 5 colder than its normal, the visitor from a 75-degree home is 55 colder
    assert np.isclose(m.loc[0, "d_coldshock"], 0.5 - 5.5) and m.loc[0, "d_heatshock"] == 0
    assert np.isclose(m.loc[0, "wind_pass"], 2.0 * 0.3) and m.loc[0, "wind_rush"] == 0
    # indoors is 70 whatever the station says; a visitor with no known home climate gets no shock
    assert m.loc[1, "d_coldshock"] == 0 and np.isclose(m.loc[1, "d_heatshock"], 4.0)


def test_linear_weather_inputs(monkeypatch):
    monkeypatch.setattr(model, "LIN_WX", weather.MATCHUP)
    rng = np.random.default_rng(1)
    n = 400
    t = pd.DataFrame({f"{s}_{c}": rng.normal(size=n) for s in "ab" for c in
                      ["pts_o", "pts_d", "epa_o", "epa_d", "p_pts_o", "p_pts_d", "p_epa_o", "p_epa_d", "elo", "kal",
                       "qb_val", "qb_delta", "rest", "travel"]})
    t["a_gp"] = t["b_gp"] = 8.0
    t["home"] = t["playoff"] = 0.0
    for c in weather.MATCHUP:
        t[c] = rng.normal(size=n)
    t["margin"] = 3 * (t["a_pts_o"] - t["b_pts_o"]) - 2 * t["d_coldshock"] + rng.normal(size=n)
    m = model.Linear().fit(t)
    assert m.wx == weather.MATCHUP and len(m.coef) == 20 and m.coef[16] < -1
    # swapping the teams flips every input, so the forecast flips too
    swap = t.rename(columns={c: ("b" + c[1:] if c.startswith("a_") else "a" + c[1:]) for c in t.columns if c[:2] in ("a_", "b_")})
    swap[weather.MATCHUP] = -t[weather.MATCHUP]
    assert np.allclose(m.predict(t), -m.predict(swap))
    # made-up games (Matchups, simulations) have no weather columns: no weather effect
    assert np.allclose(m.predict(t.drop(columns=weather.MATCHUP)), model.lin_X(t) @ m.coef[:16])
    # a model saved before weather was added predicts from lin_X alone
    old = model.Linear().fit(t.drop(columns=weather.MATCHUP))
    del old.wx
    assert len(pickle.loads(pickle.dumps(old)).predict(t)) == n


def test_archived_forecast_uses_the_run_a_day_before():
    k = pd.Timestamp("2024-12-01T18:00Z")
    rows = []
    for run, t0 in (("2024-11-30T12:00Z", 30.0), ("2024-12-01T00:00Z", 99.0)):   # the second is only 18 hours ahead
        for h in range(0, 48, 3):
            ft = pd.Timestamp(run) + pd.Timedelta(hours=h)
            rows.append({"runtime": pd.Timestamp(run), "ftime": ft, "tmp": t0 + (ft - k).total_seconds() / 3600,
                         "wsp": 10.0, "p06": 50.0 if ft.hour in (0, 18) else np.nan, "pos": 40.0, "poz": 0.0})
    s = weather.mos_summary(pd.DataFrame(rows), k)
    assert s["run"] == pd.Timestamp("2024-11-30T12:00Z")
    # 3-hourly forecasts from 16:30 to 23:00: 18, 21 -> 30 + (0 + 3) / 2
    assert abs(s["temp"] - 31.5) < 1e-9 and abs(s["wind"] - 11.51) < 1e-9
    # the 6-hour chance ending at 00:00 overlaps the window (the one ending 18:00 ends at kickoff): 50 percent, 40 of it snow
    assert abs(s["rain"] + s["snow"] - 0.5) < 1e-9 and abs(s["snow"] - 0.2) < 1e-9
    assert weather.mos_summary(pd.DataFrame(rows), pd.Timestamp("2024-11-30T20:00Z")) is None   # no run old enough


def test_site_shows_what_was_recorded():
    r = SimpleNamespace(wx_source="archive", wx_temp=40.0, wx_wind=9.0, wx_rain=0.3, wx_snow=0.0,
                        wxo_temp=36.4, wxo_wind=12.2, wxo_rain=1.0, wxo_snow=0.0)
    assert _weather(r) == {"t": 36, "w": 12, "r": 1.0, "s": 0.0, "src": "o"}
    r = SimpleNamespace(wx_source="archive", wx_temp=40.0, wx_wind=9.0, wx_rain=0.3, wx_snow=0.0,
                        wxo_temp=np.nan, wxo_wind=np.nan, wxo_rain=np.nan, wxo_snow=np.nan)
    assert _weather(r) is None              # an archived forecast is a model input, not shown as the weather
