"""Shared pieces for the weather study: the research version of the weather and stadium features, and season-ahead
backtests of the linear game model and the totals model with extra inputs.

Run from the repository root, in order (each with HIKE2VEC_LEAGUE=nfl or cfb):

    python research/weather/build.py      ESPN summaries, the modelling table, station weather, normals
                                          (build.stations() rebuilds hike2vec/stations.csv.gz)
    python research/weather/margins.py    the linear game model and the totals model with weather inputs
    python research/weather/network.py    the matchup network with weather inputs
    python research/weather/outcomes.py   scoring and results by condition, against the site's backtest
    python research/weather/totals.py     totals with forecast-sized errors in the weather
    python research/weather/college.py    the two college margin inputs together, with forecast-sized errors
    python research/weather/shipped.py    the shipped code path, season-ahead
    python research/weather/people.py     do teams or quarterbacks have their own weather effects (after shipped.py;
                                          WX_SHIPPED=1 grades teams against the forecast with the shipped inputs)
    python research/weather/winprob.py    in-game win probability with the pregame expected total (NFL)

Tables go to WX_OUT (default /tmp/hike2vec_weather). research/weather.md has the results.
"""
import os
import pickle
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from hike2vec import model, weather  # noqa: E402
from hike2vec.config import COLLEGE, FIRST_TEST_SEASON, FIRST_TRAIN_SEASON, LEAGUE  # noqa: E402

OUT = os.environ.get("WX_OUT", "/tmp/hike2vec_weather")
os.makedirs(OUT, exist_ok=True)

def team_homes(v: pd.DataFrame) -> pd.DataFrame:
    """Per team-season: its home station, longitude, whether it plays indoors, on grass, and its elevation."""
    h = v[~v["neutral"].astype(bool)].copy()
    h["lon"] = [x[1] if x else np.nan for x in h["loc"]]
    h["grass"] = h["grass"].astype(float) if "grass" in h else np.nan
    agg = h.groupby(["home_id", "season"]).agg(
        h_station=("station", lambda s: s.mode().iat[0] if s.notna().any() else None),
        h_lon=("lon", "median"), h_indoor=("indoor", "mean"), h_grass=("grass", "mean"), h_elev=("elev", "median")).reset_index()
    agg = agg.rename(columns={"home_id": "team"})
    agg["h_indoor"] = (agg["h_indoor"] > 0.5).astype(float)
    return agg


def add(T: pd.DataFrame, G: pd.DataFrame, events, wx: pd.DataFrame, nrm: pd.DataFrame) -> pd.DataFrame:
    v = weather.venue_info(G, events)
    v["lon"] = [x[1] if x else np.nan for x in v["loc"]]
    T = T.copy()
    T["event_id"] = T["event_id"].astype(str)
    w = wx.copy()
    w["event_id"] = w["event_id"].astype(str)
    T = T.drop(columns=[c for c in ("indoor", "elev", "station") if c in T])
    w = w.rename(columns={c: "wx_" + c for c in ("temp", "wind", "gust", "precip", "rain", "snow")})
    T = T.merge(w[["event_id", "station", "indoor", "elev", "wx_temp", "wx_wind", "wx_gust", "wx_precip", "wx_rain", "wx_snow", "source"]],
                on="event_id", how="left")
    vv = v.set_index(v["event_id"].astype(str))
    T["lon"] = T["event_id"].map(vv["lon"])
    T["grass_v"] = T["event_id"].map(vv["grass"]).astype(float) if "grass" in vv else np.nan
    # normals at the venue (for missing observations, and for the climatology-only test)
    nv = weather.lookup_normals(nrm, T["station"], T["date"], T["season"], T["lon"].fillna(-90))
    for c in ("temp", "wind", "rain", "snow"):
        T["n_" + c] = nv[c].to_numpy()
    T["indoor"] = T["indoor"].fillna(False).astype(bool)
    T["wx_temp"] = T["wx_temp"].fillna(T["n_temp"]).fillna(60.0)
    T["wx_wind"] = T["wx_wind"].fillna(T["n_wind"]).fillna(8.0)
    T["wx_rain"] = T["wx_rain"].fillna(False).astype(float)
    T["wx_snow"] = T["wx_snow"].fillna(False).astype(float)
    T["elev"] = T["elev"].fillna(500.0)
    # each team's home
    H = team_homes(v)
    for s in ("a", "b"):
        h = H.add_prefix(s + "_").rename(columns={f"{s}_team": f"{s}_team", f"{s}_season": "season"})
        T = T.drop(columns=[c for c in h.columns if c in T and c not in (f"{s}_team", "season")])
        T = T.merge(h, on=[f"{s}_team", "season"], how="left")
        T[f"{s}_h_indoor"] = T[f"{s}_h_indoor"].fillna(0.0)
        T[f"{s}_h_elev"] = T[f"{s}_h_elev"].fillna(500.0)
        T[f"{s}_h_grass"] = T[f"{s}_h_grass"].fillna(0.5)
        hn = weather.lookup_normals(nrm, T[f"{s}_h_station"], T["date"], T["season"], T[f"{s}_h_lon"].fillna(-90))
        T[f"{s}_h_temp"] = np.where(T[f"{s}_h_indoor"] > 0.5, weather.INDOOR_TEMP, hn["temp"].fillna(60.0))
    return T


def make(T: pd.DataFrame, clim: bool = False) -> pd.DataFrame:
    """Feature columns. clim=True uses the venue's normal weather instead of what happened."""
    out = (~T["indoor"]).astype(float)
    temp = (T["n_temp"].fillna(60.0) if clim else T["wx_temp"]).where(out > 0, weather.INDOOR_TEMP)
    wind = (T["n_wind"].fillna(8.0) if clim else T["wx_wind"]).where(out > 0, 0.0)
    rain = (T["n_rain"].fillna(0.1) if clim else T["wx_rain"]).where(out > 0, 0.0)
    snow = (T["n_snow"].fillna(0.0) if clim else T["wx_snow"]).where(out > 0, 0.0)
    F = pd.DataFrame(index=T.index)
    F["out"] = out
    F["cold"] = np.clip(45 - temp, 0, None) / 10
    F["hot"] = np.clip(temp - 80, 0, None) / 10
    F["wind"] = np.clip(wind - 5, 0, None) / 10
    F["rain"] = rain
    F["snow"] = snow
    F["elev_k"] = T["elev"] / 1000
    for s in ("a", "b"):
        ht = T[f"{s}_h_temp"]
        F[f"{s}_coldshock"] = np.clip(ht - temp, 0, None) / 10
        F[f"{s}_heatshock"] = np.clip(temp - ht, 0, None) / 10
        F[f"{s}_domeout"] = T[f"{s}_h_indoor"] * out
        F[f"{s}_altgap"] = np.clip(T["elev"] - T[f"{s}_h_elev"], 0, None) / 1000
        F[f"{s}_surf"] = (T["grass_v"].fillna(0.5) - T[f"{s}_h_grass"]).abs()
    d = lambda c: F["a_" + c] - F["b_" + c]  # noqa: E731
    F["d_coldshock"] = d("coldshock")
    F["d_heatshock"] = d("heatshock")
    F["d_domeout"] = d("domeout")
    F["d_domeout_bad"] = F["d_domeout"] * ((F["wind"] > 1) | (rain > 0.5) | (snow > 0.5) | (F["cold"] > 0)).astype(float)
    F["d_altgap"] = d("altgap")
    F["d_surf"] = d("surf")
    net = lambda c: (T["a_" + c + "_o"] - T["a_" + c + "_d"]) - (T["b_" + c + "_o"] - T["b_" + c + "_d"])  # noqa: E731
    pnet = lambda c: (T["a_p_" + c + "_o"] - T["a_p_" + c + "_d"]) - (T["b_p_" + c + "_o"] - T["b_p_" + c + "_d"])  # noqa: E731
    g = np.clip((T["a_gp"] + T["b_gp"]) / 2 / 12.0, 0, 1)
    passnet = g * net("pass") + (1 - g) * pnet("pass")
    rushnet = g * net("rush") + (1 - g) * pnet("rush")
    ptsnet = g * net("pts") + (1 - g) * pnet("pts")
    bad = F["wind"] + F["rain"] + F["snow"] + F["cold"] / 2
    F["wind_pass"] = F["wind"] * passnet
    F["wind_rush"] = F["wind"] * rushnet
    F["bad_pass"] = bad * passnet
    F["bad_rush"] = bad * rushnet
    F["bad_qb"] = bad * (T["a_qb_val"] - T["b_qb_val"])
    F["bad_pts"] = bad * ptsnet
    F["bad_elo"] = bad * (T["a_elo"] - T["b_elo"]) / 25
    F["bad"] = bad
    # totals: both offenses' passing strength in the wind
    pass_sum = lambda p: T[f"a_{p}pass_o"] + T[f"b_{p}pass_d"] + T[f"b_{p}pass_o"] + T[f"a_{p}pass_d"]  # noqa: E731
    F["wind_passsum"] = F["wind"] * (g * pass_sum("") + (1 - g) * pass_sum("p_"))
    return F


def load():
    d = pickle.load(open(f"{OUT}/T_{LEAGUE}.pkl", "rb"))
    if COLLEGE:
        from hike2vec import geo
        geo.set_college_homes(d["G"])
    wx = pd.read_parquet(weather.TABLE)
    nrm = pd.read_parquet(weather.NORMALS)
    T = add(d["T"], d["G"], d["events"], wx, nrm)
    return T, d


class LinX(model.Linear):
    def __init__(self, extra):
        self.extra = extra

    def fit(self, t):
        from sklearn.linear_model import RidgeCV
        X = np.column_stack([model.lin_X(t), t[self.extra].to_numpy(float)]) if self.extra else model.lin_X(t)
        self.sd = X.std(0) + 1e-9
        self.m = RidgeCV(alphas=np.logspace(-1, 4, 21), fit_intercept=False).fit(X / self.sd, t["margin"].to_numpy(float),
                                                                                  sample_weight=model.recency(t))
        self.coef = self.m.coef_ / self.sd
        return self

    def predict(self, t):
        X = np.column_stack([model.lin_X(t), t[self.extra].to_numpy(float)]) if self.extra else model.lin_X(t)
        return X @ self.coef


class TotX(model.Total):
    """The totals model's six team-strength inputs plus the chosen extras. The shipped model adds the weather inputs
    on its own when the table has them, so that's switched off here to keep the baseline clean."""

    def __init__(self, extra):
        self.extra = extra

    def fit(self, t):
        from sklearn.linear_model import RidgeCV
        self.wx = False
        self.m = RidgeCV(alphas=np.logspace(-1, 3, 9)).fit(self._X(t), t["total"].to_numpy(float), sample_weight=model.recency(t))
        return self

    def _X(self, t):
        self.wx = False
        base = model.Total._X(self, t)
        return np.column_stack([base, t[self.extra].to_numpy(float)]) if self.extra else base


def run(T, lin_extra=None, tot_extra=None, last=2025, totals=True):
    done = T[T["margin"].notna()]
    out = []
    coefs = []
    for S in range(FIRST_TEST_SEASON, last + 1):
        tr = done[(done["season"] >= FIRST_TRAIN_SEASON) & (done["season"] < S)]
        te = done[done["season"] == S]
        m = LinX(lin_extra or []).fit(tr)
        r = te[["season", "event_id", "margin", "total", "home_line", "total_line", "stype"]].copy()
        r["pred"] = m.predict(te)
        if totals:
            tm = TotX(tot_extra or []).fit(tr)
            r["tpred"] = tm.predict(te)
        out.append(r)
        coefs.append(m.coef[-len(lin_extra):] if lin_extra else [])
    bt = pd.concat(out, ignore_index=True)
    bt["sigma"] = model.DEFAULT_SIGMA
    for S in sorted(bt["season"].unique()):
        prev = bt[bt["season"] < S]
        if len(prev) > 500:
            bt.loc[bt["season"] == S, "sigma"] = model.fit_sigma(prev["pred"], prev["margin"])
    y = model.outcome(bt["margin"])
    bt["ll"] = model.log_loss(y, model.prob(bt["pred"], bt["sigma"]))
    return bt, coefs


def compare(base, var, label):
    d = (var["ll"] - base["ll"]).to_numpy()
    lo, hi = model._boot_ci(d)
    by = (var.groupby("season")["ll"].mean() - base.groupby("season")["ll"].mean())
    res = {"label": label, "ll": round(var["ll"].mean(), 4), "d_ll": round(d.mean(), 5), "ci": (round(lo, 5), round(hi, 5)),
           "seasons_better": f"{(by < 0).sum()}/{len(by)}"}
    if "tpred" in var:
        e0 = base["total"] - base["tpred"]
        e1 = var["total"] - var["tpred"]
        res["tot_rmse"] = round(float(np.sqrt((e1 ** 2).mean())), 3)
        res["d_tot_rmse"] = round(float(np.sqrt((e1 ** 2).mean()) - np.sqrt((e0 ** 2).mean())), 3)
        dm = (e1 ** 2 - e0 ** 2).to_numpy()
        lo2, hi2 = model._boot_ci(dm)
        res["d_tot_mse_ci"] = (round(dm.mean(), 2), round(lo2, 2), round(hi2, 2))
    return res
