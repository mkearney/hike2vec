"""Weather and roofs: station records to kickoff conditions, the totals model's weather inputs, and the site's copy."""
import pickle
from types import SimpleNamespace

import numpy as np
import pandas as pd
import requests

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


def _table(n=400, seed=0):
    rng = np.random.default_rng(seed)
    t = pd.DataFrame({f"{s}_{c}": rng.normal(0, sd, n) for s in "ab" for c, sd in
                      (("scoring", 3), ("pace", 3), ("kal", 5), ("epa_o", 0.1), ("epa_d", 0.1), ("qb_val", 0.1))})
    t["lg_total"] = 44.0
    t["season"] = 2020
    raw = pd.DataFrame({"indoor": rng.random(n) < 0.3, "temp": rng.normal(55, 15, n), "wind": rng.gamma(3, 3, n),
                        "rain": (rng.random(n) < 0.15).astype(float), "snow": 0.0, "elev": 500.0})
    f = weather.features(raw)
    t["total"] = (44 + t["a_scoring"] + t["b_scoring"] + 20 * (t["a_qb_val"] + t["b_qb_val"]) - 4 * f["wind"]
                  - 3 * f["rain"] + rng.normal(0, 3, n))
    return pd.concat([t, f], axis=1)


def test_total_learns_its_inputs_and_exports_them_by_name():
    t = _table()
    m = model.Total().fit(t)
    coef = dict(zip(model.TOTAL_NAMES + weather.WX, m.m.coef_ / m.sd))
    assert coef["wind"] < -2 and coef["scoring"] > 0.7 and coef["qbs"] > 10
    # the Matchups page gets the named inputs without the weather, and average conditions folded into the intercept
    e = m.export()
    assert e["names"] == model.TOTAL_NAMES and len(e["coef"]) == len(e["names"])
    avg = t.assign(**{c: t[c].mean() for c in weather.WX})
    browser = m._X(avg)[:, :len(e["names"])] @ np.array(e["coef"]) + e["b"]
    assert np.allclose(browser, m.predict(avg), atol=1e-3)
    # without weather in the table, the model does without it
    dry = model.Total().fit(t.drop(columns=weather.WX))
    assert dry.wx == [] and len(dry.predict(t)) == len(t)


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
    n, k = 400, len(model.LIN_NAMES)
    t = pd.DataFrame({f"{s}_{c}": rng.normal(size=n) for s in "ab" for c in
                      ["elo", "kal", "play", "qb_val", "qb_delta", "rest", "travel"]})
    t["a_gp"] = t["b_gp"] = 8.0
    t["home"] = t["playoff"] = 0.0
    for c in weather.MATCHUP:
        t[c] = rng.normal(size=n)
    t["margin"] = 3 * (t["a_kal"] - t["b_kal"]) - 2 * t["d_coldshock"] + rng.normal(size=n)
    m = model.Linear().fit(t)
    assert m.wx == weather.MATCHUP and m.names()[k:] == weather.MATCHUP and m.coef[m.names().index("d_coldshock")] < -1
    # swapping the teams flips every input, so the forecast flips too
    swap = t.rename(columns={c: ("b" + c[1:] if c.startswith("a_") else "a" + c[1:]) for c in t.columns if c[:2] in ("a_", "b_")})
    swap[weather.MATCHUP] = -t[weather.MATCHUP]
    assert np.allclose(m.predict(t), -m.predict(swap))
    # made-up games (Matchups, simulations) have no weather columns: no weather effect
    assert np.allclose(m.predict(t.drop(columns=weather.MATCHUP)), model.lin_X(t) @ m.coef[:k])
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


def test_college_station_files_for_2020_reach_the_spring_games(monkeypatch, tmp_path):
    monkeypatch.setattr(weather, "OBS", tmp_path)
    monkeypatch.setattr(weather, "COLLEGE", True)
    asked = []
    head = "station,valid,tmpf,sknt,gust,p01i,wxcodes\n"
    monkeypatch.setattr(weather, "get", lambda url, timeout: asked.append(url) or SimpleNamespace(text=head + "GRB,2021-04-17 18:00,50,8,M,0,M\n"))
    weather._write(tmp_path / "2020" / "KGRB.csv.gz", head)          # saved before the window reached the spring
    assert weather.observations("KGRB", 2020)["tmpf"].tolist() == [50.0]
    assert "year2=2021&month2=5&day2=31" in asked[0]
    assert weather._window(2021)[1] == pd.Timestamp("2022-02-20", tz="UTC") and weather._file(tmp_path, "KGRB", 2021).name == "KGRB.csv.gz"
    monkeypatch.setattr(weather, "COLLEGE", False)
    assert weather._window(2020)[1] == pd.Timestamp("2021-02-20", tz="UTC") and not len(weather.observations("KGRB", 2020))


def test_a_dead_archive_is_asked_three_times(monkeypatch):
    asked = []

    def get(url, timeout):
        asked.append(url)
        if url == "404":
            raise requests.HTTPError("404")
        if url == "down":
            raise RuntimeError("failed GET")
        return SimpleNamespace(text="ok")

    def ask(url):
        try:
            return weather._ask(url, 1)
        except Exception as e:
            return type(e).__name__
    monkeypatch.setattr(weather, "get", get)
    monkeypatch.setattr(weather, "_failed", 0)
    assert [ask(u) for u in ("down", "down", "up", "404", "404", "404", "up")] == ["RuntimeError"] * 2 + ["ok"] + ["HTTPError"] * 3 + ["ok"]
    assert [ask("down") for _ in range(5)] == ["RuntimeError"] * 5 and len(asked) == 7 + 3
    assert ask("up") == "RuntimeError" and len(asked) == 10


def test_site_shows_what_was_recorded():
    r = SimpleNamespace(wx_source="archive", wx_temp=40.0, wx_wind=9.0, wx_rain=0.3, wx_snow=0.0,
                        wxo_temp=36.4, wxo_wind=12.2, wxo_rain=1.0, wxo_snow=0.0)
    assert _weather(r) == {"t": 36, "w": 12, "r": 1.0, "s": 0.0, "src": "o"}
    r = SimpleNamespace(wx_source="archive", wx_temp=40.0, wx_wind=9.0, wx_rain=0.3, wx_snow=0.0,
                        wxo_temp=np.nan, wxo_wind=np.nan, wxo_rain=np.nan, wxo_snow=np.nan)
    assert _weather(r) is None              # an archived forecast is a model input, not shown as the weather
