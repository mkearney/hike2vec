"""NFL prospect models for college football: where players will be drafted, and who sticks in the NFL.

Data (free, public, all ESPN; draft.py):
* Every college player-season since 2008 from the box scores and play-by-play this site already builds: per-game
  production, shares of the team's production (targets, rushes, receiving yards, tackles, sacks, tackles for loss,
  passes defensed), EPA per play by role, the team's strength and level, and last season's numbers.
* College bios: position, listed height and weight, date of birth (age on draft day) and class.
* NFL drafts 2009-2026 (the label) and every prospect ESPN listed each year with its pre-draft overall rank (a
  benchmark, never a model input). ESPN uses one athlete id in college and the NFL, so links are exact.
* NFL careers from the NFL side of this site: games with a box-score line in a player's first four NFL seasons.

Labels
* pick_now: the pick a player went at in the draft right after a season (draft year = season + 1). Earlier seasons of
  a future pick count as "not drafted this year", as do players who returned to school.
* NFL regular: a box-score line in at least half of the team's regular-season games over the first four NFL seasons
  (SUCCESS_G of 68). Undrafted players and players who never reach the NFL count as zero games.

Offensive linemen have no individual box-score stats in public data, so they aren't on the board. Everything a model
sees is knowable at the time: a season's per-game rates and shares work the same for a finished season and one that
is still going.
"""
from __future__ import annotations

import datetime as dt
import json
import pickle

import numpy as np
import pandas as pd

from . import draft, players
from .config import ARTIFACTS, FIRST_SEASON, HIST, ROOT, current_season

THRESHOLDS = (10, 32, 100, 300)       # top 10, first round, top 100 (about three rounds), drafted at all (any of ~260)
K_ALL, K_FR = "p300", "p32"
FIRST_ROUND = 32
SUCCESS_G, WINDOW = 34, 4             # NFL regular: 34+ of ~68 regular-season games in the first four NFL seasons
FIRST_TEST = 2012                     # first backtest season (2013 draft), with three earlier drafts to learn from
MODEL_PATH = ARTIFACTS / "prospects.pkl"
BT_PATH = ARTIFACTS / "prospects_backtest.json"
NFL_OUT = HIST / "nfl_careers.parquet"

POS_GROUP = {"QB": "QB", "RB": "RB", "FB": "RB", "HB": "RB", "WR": "WR", "TE": "TE",
             "DE": "DL", "DT": "DL", "NT": "DL", "DL": "DL", "EDGE": "DL",
             "LB": "LB", "ILB": "LB", "OLB": "LB", "MLB": "LB", "WLB": "LB", "SLB": "LB",
             "CB": "DB", "S": "DB", "SAF": "DB", "FS": "DB", "SS": "DB", "DB": "DB",
             "PK": "ST", "K": "ST", "P": "ST", "LS": "ST",
             "OT": "OL", "T": "OL", "G": "OL", "OG": "OL", "C": "OL", "OL": "OL", "IOL": "OL"}
GROUPS = ["QB", "RB", "WR", "TE", "DL", "LB", "DB", "ST"]
POWER = {"SEC", "Big Ten", "Big 12", "ACC"}             # plus the Pac-12 through 2023 and the Big East through 2012
NOTRE_DAME = "87"

PER_G = ["pass_yds", "pass_td", "pass_int", "rush_att", "rush_yds", "rush_td", "rec", "rec_yds", "rec_td", "tackles",
         "solo", "sacks", "tfl", "pd", "ints", "ff", "kr_yds", "pr_yds", "fgm", "punt_yds"]
SHARE = {"sh_tgt": "tgt_n", "sh_rush": "rush_att", "sh_rec_yds": "rec_yds", "sh_rec_td": "rec_td", "sh_rush_yds": "rush_yds",
         "sh_pass_yds": "pass_yds", "sh_tackles": "tackles", "sh_sacks": "sacks", "sh_tfl": "tfl", "sh_pd": "pd", "sh_ints": "ints"}
FEATURES = (["age", "ht", "wt", "bmi", "cls", "n_seasons", "g", "team_net", "power", "fbs", "conf_net"]
            + [f"{c}_g" for c in PER_G] + list(SHARE)
            + ["db_n_g", "db_val", "db_imp", "rush_n_g", "rush_val", "rush_imp", "tgt_n_g", "tgt_val", "tgt_imp",
               "ypa", "ypc", "ypr", "int_rate", "best_imp", "prev_best_imp", "prev_sh_main", "car_g",
               "car_sacks", "car_tfl", "car_pd_ints", "car_tds", "sh_main",
               "ped", "ped100", "ht_z", "wt_z", "bmi_z", "main_g", "main_g_pct", "sh_main_pct", "best_imp_pct", "prev_main_pct",
               "yrs_hs"]
            + [f"pos_{p}" for p in GROUPS])
BASE_COLS = ["pos_QB", "pos_RB", "pos_WR", "pos_TE", "pos_DL", "pos_LB", "pos_DB", "wt", "power", "cls", "team_net"]


# ------------------------------------------------------------------ the table
def _draft_day(season: int) -> pd.Timestamp:
    return pd.Timestamp(dt.date(season + 1, 4, 25), tz="UTC")


def _power(conf: str | None, season: int, team: str) -> bool:
    return bool(conf in POWER or (conf == "Pac-12" and season <= 2023) or (conf == "Big East" and season <= 2012)
                or team == NOTRE_DAME)


def nfl_careers(drafts: pd.DataFrame, pro_ids: dict | None = None) -> pd.DataFrame:
    """Games with a box-score line in each drafted player's first four NFL seasons (from the NFL side's box scores
    when the NFL cache is on disk, else the committed copy)."""
    nfl = ROOT / "data" / "nfl" / "processed"
    files = sorted(nfl.glob("players_*.parquet"))
    if not files:
        return pd.read_parquet(NFL_OUT) if NFL_OUT.exists() else pd.DataFrame(columns=["athlete_id", "nfl_g", "nfl_last"])
    box = pd.concat([pd.read_parquet(f, columns=["athlete_id", "event_id", "season", "stype"]) for f in files])
    box = box[box["stype"] == 2].drop_duplicates(["athlete_id", "event_id"])
    last = int(box["season"].max())
    per = box.groupby(["athlete_id", "season"]).size().rename("g").reset_index()
    d = (drafts.dropna(subset=["athlete_id"]).assign(_d=drafts["overall"].notna()).sort_values(["_d", "year"])
         .drop_duplicates("athlete_id", keep="last"))
    # NFL id: from the draft record, else the college bio's link to the player's NFL profile, else the same id
    nid = d["nfl_id"] if "nfl_id" in d else pd.Series(None, index=d.index, dtype=object)
    nid = nid.fillna(d["athlete_id"].map(pro_ids or {})).fillna(d["athlete_id"])
    d = d.assign(nfl_id=nid)[["athlete_id", "nfl_id", "year"]]
    x = per.rename(columns={"athlete_id": "nfl_id"}).merge(d, on="nfl_id")
    x = x[(x["season"] >= x["year"]) & (x["season"] < x["year"] + WINDOW)]
    out = d.merge(x.groupby("athlete_id")["g"].sum().rename("nfl_g").reset_index(), on="athlete_id", how="left")
    out["nfl_g"] = out["nfl_g"].fillna(0)
    out["nfl_last"] = last
    out[["athlete_id", "nfl_g", "nfl_last"]].to_parquet(NFL_OUT, index=False)
    return out[["athlete_id", "nfl_g", "nfl_last"]]


DEF = ["tackles", "solo", "sacks", "tfl", "pd", "ints", "ff"]
def _nk(x) -> str:
    import re
    return re.sub(r"[^a-z]", "", re.sub(r"\b(jr|sr|ii|iii|iv|v)\b\.?", "", str(x).lower()))


def attach_class(T: pd.DataFrame, refresh: bool = False) -> pd.DataFrame:
    """Each player's high-school recruiting class (ESPN): by athlete id where ESPN links it, else by name, a class
    up to two years before the player's first college season, and position group, only when exactly one recruit fits. A
    player is draft-eligible three years after the recruit's class (the NFL's rule); yrs_hs counts the years since."""
    R = draft.recruits(range(draft.FIRST_CLASS, int(T["season"].max()) + 1), refresh_last=refresh).copy()
    R["rgrp"] = R["rec_pos"].map(POS_GROUP)
    first = T.groupby("athlete_id").agg(s0=("season", "min"), name=("name", "last"), grp=("grp", "last")).reset_index()
    by_id = R.dropna(subset=["athlete_id"]).sort_values("class").drop_duplicates("athlete_id").set_index("athlete_id")["class"]
    hit = first[first["athlete_id"].isin(by_id.index)].assign(rec_class=lambda d: d["athlete_id"].map(by_id))
    rest = first[~first["athlete_id"].isin(by_id.index)].assign(nk=lambda d: d["name"].map(_nk))
    R["nk"] = R["rec_name"].map(_nk)
    m = rest.merge(R[["nk", "class", "rgrp"]], on="nk")
    m = m[(m["class"] >= m["s0"] - 2) & (m["class"] <= m["s0"]) & (m["s0"] > FIRST_SEASON)]   # 2008: may be mid-career
    m = m[(m["rgrp"] == m["grp"]) | (m.groupby("athlete_id")["nk"].transform("size") == 1)]
    m = m[m.groupby("athlete_id")["nk"].transform("size") == 1].rename(columns={"class": "rec_class"})
    rc = pd.concat([hit[["athlete_id", "rec_class"]], m[["athlete_id", "rec_class"]]], ignore_index=True)
    T = T.drop(columns=[c for c in ("rec_class",) if c in T]).merge(rc, on="athlete_id", how="left")
    T["yrs_hs"] = T["season"] - T["rec_class"] + 1                  # 3 = third college season: first eligible
    T["eligible"] = ~(T["yrs_hs"] < 3)
    return T


def _add_defense(allp: pd.DataFrame, st: dict, seasons, teams) -> pd.DataFrame:
    """Defensive season totals from ESPN's stats pages (draft.season_defense): the larger of those and the box-score
    sums for players in the box scores, and a row for every defender the box scores never list (before 2023 they
    list almost none). Such a player's games are the team's games that season."""
    DF = draft.defense(seasons, refresh_last=st.get("mode") != "publish")
    DF = DF[DF["team_id"].isin(teams)].drop_duplicates(["athlete_id", "season"]).copy()
    # ESPN has no passes defensed for 2009-2015 (all zeros): unknown, not zero
    no_pd = DF.groupby("season")["pd"].transform("sum") < 1000
    DF.loc[no_pd, "pd"] = np.nan
    G = st["G"]
    tg = pd.concat([G[["season", "home_id"]].rename(columns={"home_id": "team_id"}),
                    G[["season", "away_id"]].rename(columns={"away_id": "team_id"})]).groupby(["season", "team_id"]).size().rename("team_g")
    k = ["athlete_id", "season"]
    have = pd.MultiIndex.from_frame(allp[k])
    new = DF[~pd.MultiIndex.from_frame(DF[k]).isin(have)].copy()
    new = new.join(tg, on=["season", "team_id"]).rename(columns={"team_g": "g"})
    new = new[new["g"].notna()]
    allp = pd.concat([allp, new[k + ["team_id", "name", "g"]]], ignore_index=True)
    allp = allp.merge(DF[k + DEF + ["stat_pos"]].rename(columns={c: c + "_espn" for c in DEF}), on=k, how="left")
    for c in DEF:
        if c not in allp:
            allp[c] = np.nan
        allp[c] = allp[[c, c + "_espn"]].max(axis=1)
    return allp.drop(columns=[c + "_espn" for c in DEF])


def build_table(st: dict) -> pd.DataFrame:
    """One row per college player-season (players with real production), with features and labels."""
    from .parse import load
    S_now = st["S_now"]
    seasons = range(FIRST_SEASON, S_now + 1)
    box = load("players", seasons)
    teams = set(st["G"]["home_id"]) | set(st["G"]["away_id"])
    box = box[box["team_id"].isin(teams)]
    rep = st["rep"] if "rep" in st else players.role_epa(st["P"])
    allp = pd.concat([players.season_table(box, rep, s).assign(season=s) for s in seasons], ignore_index=True)
    allp = _add_defense(allp, st, seasons, teams)
    T = allp[(allp["g"] >= 3)].copy()
    act = ((T["pass_att"].fillna(0) >= 20) | (T["rush_att"].fillna(0) >= 15) | (T["rec"].fillna(0) >= 5) | (T["tackles"].fillna(0) >= 10)
           | (T["sacks"].fillna(0) >= 1) | (T["ints"].fillna(0) >= 1) | (T["pd"].fillna(0) >= 2) | (T["fga"].fillna(0) >= 3)
           | (T["punts"].fillna(0) >= 10) | (T["tfl"].fillna(0) >= 2))
    T = T[act].copy()
    # team totals for shares (every player on the team that season, not just the ones kept)
    tt = allp.groupby(["season", "team_id"])[list(set(SHARE.values()))].sum(min_count=1).add_prefix("team_")
    T = T.join(tt, on=["season", "team_id"])
    for k, c in SHARE.items():
        T[k] = (T[c].fillna(0) / T[f"team_{c}"].replace(0, np.nan)).clip(0, 1)
    gp = T["g"].clip(lower=1)
    for c in PER_G:
        T[f"{c}_g"] = T[c].fillna(0) / gp
    for r in ("db", "rush", "tgt"):
        T[f"{r}_n_g"] = T[f"{r}_n"].fillna(0) / gp
        T.loc[T[f"{r}_n"].fillna(0) < 5, [f"{r}_val", f"{r}_imp"]] = np.nan
    T["ypa"] = T["pass_yds"] / T["pass_att"].where(T["pass_att"] >= 20)
    T["ypc"] = T["rush_yds"] / T["rush_att"].where(T["rush_att"] >= 15)
    T["ypr"] = T["rec_yds"] / T["rec"].where(T["rec"] >= 5)
    T["int_rate"] = T["pass_int"] / T["pass_att"].where(T["pass_att"] >= 20)
    T["best_imp"] = T[["db_imp", "rush_imp", "tgt_imp"]].max(axis=1)
    # team strength and level that season (season-end adjusted net points; this season so far for the current one)
    fin = st["finals"].assign(team_net=lambda d: d["pts_o"] - d["pts_d"])[["season", "team", "team_net"]]
    cur = st["snap_now"].assign(team_net=lambda d: d["pts_o"] - d["pts_d"], season=S_now)[["season", "team", "team_net"]]
    tn = pd.concat([fin[fin["season"] < S_now], cur]).rename(columns={"team": "team_id"})
    T = T.merge(tn, on=["season", "team_id"], how="left")
    M = st["members"]
    T["conf"] = [M.get(s, {}).get(t, {}).get("conf") for s, t in zip(T["season"], T["team_id"])]
    T["fbs"] = [float(M.get(s, {}).get(t, {}).get("level") == "FBS") for s, t in zip(T["season"], T["team_id"])]
    T["power"] = [float(_power(c, s, t)) for c, s, t in zip(T["conf"], T["season"], T["team_id"])]
    T["conf_net"] = T.groupby(["season", "conf"])["team_net"].transform("mean")
    # bios
    B = draft.bios(T["athlete_id"].unique())
    pro_ids = B.dropna(subset=["pro_id"]).set_index("athlete_id")["pro_id"].to_dict() if "pro_id" in B else {}
    T = T.merge(B[["athlete_id", "pos", "ht", "wt", "dob", "exp_years"]].rename(columns={"pos": "bio_pos"}), on="athlete_id", how="left")
    T["grp"] = T["bio_pos"].map(POS_GROUP).fillna(T["stat_pos"].map(POS_GROUP))
    z = lambda c: T[c].fillna(0)  # noqa: E731
    fallback = np.select(
        [z("db_n") > 30, z("rush_n") > z("tgt_n") + 10, z("tgt_n") > 10, z("fga") + z("punts") > 0,
         z("pd") + z("ints") > z("sacks") + z("tfl") / 2],
        ["QB", "RB", "WR", "ST", "DB"], "LB")       # position from the player's stats, when ESPN has no bio
    T["grp"] = T["grp"].fillna(pd.Series(fallback, index=T.index))
    T = T[T["grp"] != "OL"].copy()
    for p in GROUPS:
        T[f"pos_{p}"] = (T["grp"] == p).astype(float)
    T["bmi"] = 703 * T["wt"] / T["ht"] ** 2
    dob = pd.to_datetime(T["dob"], utc=True, errors="coerce")
    T["age"] = (T["season"].map(_draft_day) - dob).dt.days / 365.25
    # class: seasons seen so far, and ESPN's class counted back from the player's last season
    T = T.sort_values(["athlete_id", "season"])
    T["n_seasons"] = T.groupby("athlete_id").cumcount() + 1
    last = T.groupby("athlete_id")["season"].transform("max")
    T["cls"] = (T["exp_years"] - (last - T["season"])).clip(1, 6).fillna(T["n_seasons"])
    T["last"] = last
    # the main job's share (targets, rushes, tackles or sacks, by position) and last season's numbers
    main = {"QB": "sh_pass_yds", "RB": "sh_rush", "WR": "sh_tgt", "TE": "sh_tgt", "DL": "sh_sacks", "LB": "sh_tackles", "DB": "sh_pd", "ST": "sh_tackles"}
    T["sh_main"] = [r[main[g]] if g in main else np.nan for r, g in zip(T[list(set(main.values()))].to_dict("records"), T["grp"])]
    g = T.groupby("athlete_id")
    T["prev_best_imp"] = g["best_imp"].shift(1)
    T["prev_sh_main"] = g["sh_main"].shift(1)
    T["car_g"] = g["g"].cumsum()
    T["car_sacks"] = g["sacks"].cumsum()
    T["car_tfl"] = g["tfl"].cumsum()
    T["car_pd_ints"] = (T["pd"].fillna(0) + T["ints"].fillna(0)).groupby(T["athlete_id"]).cumsum()
    T["car_tds"] = (T["pass_td"].fillna(0) + T["rush_td"].fillna(0) + T["rec_td"].fillna(0)).groupby(T["athlete_id"]).cumsum()
    # labels: the draft right after this season, ESPN's pre-draft board (benchmark), NFL careers
    D = draft.drafts(range(draft.FIRST_DRAFT, S_now + 2), refresh_last=st.get("mode") != "publish")
    D = D.dropna(subset=["athlete_id"]).sort_values("year").drop_duplicates(["athlete_id", "year"])
    D["season"] = D["year"] - 1
    T = T.merge(D[["athlete_id", "season", "overall", "round", "espn_ovr", "espn_grade", "pos"]].rename(columns={"pos": "draft_pos"}),
                on=["athlete_id", "season"], how="left")
    T["pick_now"] = T["overall"]
    T["drafted"] = T["pick_now"].notna()
    car = nfl_careers(D, pro_ids)
    T = T.merge(car, on="athlete_id", how="left")
    # draft year: the year the player was picked, else the last year ESPN listed the player
    picked = (D.assign(_d=D["overall"].notna()).sort_values(["_d", "year"]).drop_duplicates("athlete_id", keep="last")
              [["athlete_id", "year"]].rename(columns={"year": "draft_year"}))
    T = T.merge(picked, on="athlete_id", how="left")
    T["nfl_g"] = T["nfl_g"].fillna(0)
    T = _relative(T)
    T = attach_class(T, refresh=st.get("mode") != "publish")
    nfl_last = int(car["nfl_last"].max()) if len(car) and car["nfl_last"].notna().any() else S_now - 1
    T["mature"] = T["season"] + 1 + WINDOW - 1 <= nfl_last            # the NFL window after this season is complete
    T["final"] = T["season"] == T["last"]
    T["success"] = (T["nfl_g"] >= SUCCESS_G) & (T["draft_year"] == T["season"] + 1)
    T["nfl_g_now"] = np.where(T["draft_year"] == T["season"] + 1, T["nfl_g"], 0.0)
    for c in FEATURES:
        if c not in T:
            T[c] = np.nan
    return T.reset_index(drop=True)


def _relative(T: pd.DataFrame) -> pd.DataFrame:
    """Features relative to peers: the school's recent draft history, size against the position, and production
    against the position that season."""
    dr = T[T["drafted"]].groupby(["team_id", "season"]).agg(n=("drafted", "size"), n100=("pick_now", lambda x: (x <= 100).sum()))
    keys = T[["team_id", "season"]].drop_duplicates()
    ped = []
    for k in (1, 2, 3):          # picks from this school in the three drafts before this season ended
        x = keys.assign(season=keys["season"] - k).join(dr, on=["team_id", "season"])[["n", "n100"]].fillna(0)
        ped.append(x.to_numpy())
    pv = np.sum(ped, axis=0) / 3
    keys = keys.assign(ped=pv[:, 0], ped100=pv[:, 1])
    T = T.drop(columns=[c for c in ("ped", "ped100") if c in T]).merge(keys, on=["team_id", "season"], how="left")
    for c in ("ht", "wt", "bmi"):
        g = T.groupby("grp")[c]
        T[c + "_z"] = (T[c] - g.transform("mean")) / g.transform("std")
    z = lambda c: T[c].fillna(0)  # noqa: E731
    main = {"QB": z("pass_yds_g"), "RB": z("rush_yds_g"), "WR": z("rec_yds_g"), "TE": z("rec_yds_g"), "LB": z("tackles_g"),
            "DL": z("sacks_g") + z("tfl_g") / 2, "DB": T["pd_g"] + 2 * z("ints_g"), "ST": z("fgm_g")}
    T["main_g"] = np.nan
    for p, v in main.items():
        m = T["grp"] == p
        T.loc[m, "main_g"] = v[m]
    for c in ("main_g", "sh_main", "best_imp"):
        T[c + "_pct"] = T.groupby(["season", "grp"])[c].rank(pct=True)
    T["prev_main_pct"] = T.sort_values("season").groupby("athlete_id")["main_g_pct"].shift(1)
    return T


# ------------------------------------------------------------------ models
class _Safe:
    """A model that drops columns with fewer than two distinct values before fitting (this scikit-learn's histogram
    binning fails on them; it happens with sparse features in small samples)."""

    def __init__(self, make):
        self.make = make

    def fit(self, X, y):
        self.keep = [c for c in X.columns if X[c].nunique() > 1]
        self.m = self.make().fit(X[self.keep], y)
        del self.make                       # a fitted model keeps no lambda, so it pickles
        return self

    def predict(self, X):
        return self.m.predict(X[self.keep])

    def predict_proba(self, X):
        return self.m.predict_proba(X[self.keep])


def _hgb(seed=0, kind="clf"):
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
    kw = dict(max_iter=400, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=40, l2_regularization=1.0, random_state=seed)
    return HistGradientBoostingClassifier(**kw) if kind == "clf" else HistGradientBoostingRegressor(**kw)


def _glm(est):
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), est)


def draft_rows(T):
    return T[T["season"] < current_season()]


def success_rows(T):
    """Final college seasons whose NFL window is complete (the draft-time view)."""
    return T[T["mature"] & T["final"]]


PICKS = np.arange(1, 263)
MU_AVG, SHRINK_P = float(np.log(262 / 130)), 0.05     # an average pick (log scale), and the shrinkage constant


class DraftModel:
    """Two stages ("hgb"): P(drafted in the next draft), and, learned from drafted players only, where a player goes if
    is drafted (log of 262 / pick, with a normal error whose spread comes from the training residuals). Together
    they give P(pick <= k) for every k, an expected pick, and the board's draft score. The second stage sees
    only drafted players, so it spends all its capacity on order. "logit" is the simple-scout baseline: logistic
    and linear models on position, weight, class, power-conference team and team strength."""

    def __init__(self, kind="hgb"):
        self.kind = kind

    def fit(self, D):
        from sklearn.ensemble import HistGradientBoostingRegressor
        from sklearn.linear_model import LogisticRegression, Ridge
        if "eligible" in D:            # players too few years out of high school can't be drafted: not a lesson to learn
            D = D[D["eligible"]]
        cols = FEATURES if self.kind == "hgb" else BASE_COLS
        self.cols = [c for c in cols if D[c].nunique() > 1]    # a constant column breaks the binning
        y = D["drafted"].to_numpy(bool)
        dd = D[y]
        yv = np.log(262 / dd["pick_now"].to_numpy(float))
        if self.kind == "hgb":
            make_c = lambda: _hgb()  # noqa: E731
            make_r = lambda: HistGradientBoostingRegressor(max_iter=300, learning_rate=0.04, max_leaf_nodes=8,  # noqa: E731
                                                           min_samples_leaf=20, l2_regularization=2.0, random_state=0)
        else:
            make_c = lambda: _glm(LogisticRegression(C=0.5, max_iter=3000))  # noqa: E731
            make_r = lambda: _glm(Ridge(alpha=10.0))  # noqa: E731
        self.c = _Safe(make_c).fit(D[self.cols], y)
        self.r = _Safe(make_r).fit(dd[self.cols], yv)
        # the spread of where a drafted player goes around the prediction, from 5-fold out-of-fold residuals
        fold = np.arange(len(dd)) % 5
        oof = np.zeros(len(dd))
        for f in range(5):
            m = fold == f
            oof[m] = _Safe(make_r).fit(dd[self.cols][~m], yv[~m]).predict(dd[self.cols][m])
        self.sd = float(np.std(yv - oof))
        return self

    def predict(self, D) -> pd.DataFrame:
        from scipy.stats import norm
        out = pd.DataFrame(index=D.index)
        p = self.c.predict_proba(D[self.cols])[:, 1]
        if "eligible" in D:
            p = p * D["eligible"].to_numpy(float)
        mu = self.r.predict(D[self.cols])
        for k in THRESHOLDS:
            kk = min(k, 262)
            out[f"p{k}"] = p * (1 - norm.cdf((np.log(262 / kk) - mu) / self.sd)) if k < 262 else p
        out[K_ALL] = p
        # expected value of the pick: P(drafted) x the average pick value under the player's conditional pick distribution
        edges = np.log(262 / np.r_[PICKS - 0.5, 262.5])
        cdf = norm.cdf((edges[None, :] - mu[:, None]) / self.sd)
        probs = cdf[:, :-1] - cdf[:, 1:]
        probs = probs / probs.sum(1, keepdims=True)
        # the board's order: P(drafted) x (262 / pick)^2, with the "if drafted" projection pulled toward an average
        # pick for players unlikely to be drafted at all (it was learned from drafted players only, so it extrapolates
        # for long shots). This weighs where a player would go about as much as whether the player goes; in the backtest it beat the
        # expected value on a hoop2vec-style pick-value curve on draft order and first-round hits.
        ms = MU_AVG + (mu - MU_AVG) * p / (p + SHRINK_P)
        out["draft_value"] = p * np.exp(2 * ms)
        out["exp_pick"] = probs @ PICKS
        out["mu"] = mu
        return out


class SuccessModel:
    """P(NFL regular) and expected NFL games from college features, at a player's final college season."""

    def __init__(self, kind="glm", C=0.05):
        self.kind, self.C = kind, C

    def fit(self, D):
        from sklearn.linear_model import LogisticRegression, PoissonRegressor
        cols = FEATURES if self.kind == "glm" else BASE_COLS
        self.cols = [c for c in cols if D[c].nunique() > 1]
        self.s = _glm(LogisticRegression(C=self.C, max_iter=4000)).fit(D[self.cols], D["success"].astype(bool))
        if self.kind == "glm":
            self.r = _glm(PoissonRegressor(alpha=0.5, max_iter=3000)).fit(D[self.cols], D["nfl_g_now"].to_numpy(float))
        return self

    def predict(self, D) -> pd.DataFrame:
        out = pd.DataFrame(index=D.index)
        out["p_success"] = self.s.predict_proba(D[self.cols])[:, 1]
        if self.kind == "glm":
            out["exp_g"] = np.clip(self.r.predict(D[self.cols]), 0, 17 * WINDOW)   # a log link can run past 4 seasons
        return out

    def coefficients(self) -> pd.Series:
        return pd.Series(self.s[-1].coef_[0], index=self.cols).sort_values()


# ------------------------------------------------------------------ backtest
def _auc(y, s):
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y, bool)
    s = np.asarray(s, float)
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else np.nan


def _ll(y, p):
    p = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)
    y = np.asarray(y, float)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def _spear(a, b):
    from scipy.stats import spearmanr
    return float(spearmanr(a, b).statistic) if len(a) > 5 else np.nan


def backtest(T):
    """Forward-chained by draft: train on seasons before Y, predict season Y's board for the draft after it. ESPN's
    pre-draft overall rank is the expert benchmark (never an input); a simple-scout logistic is the baseline."""
    D = draft_rows(T)
    rows = []
    for Y in range(FIRST_TEST, current_season()):
        tr, te = D[D["season"] < Y], D[D["season"] == Y]
        if te.empty or te["drafted"].sum() == 0:
            continue
        pm = DraftModel("hgb").fit(tr).predict(te)
        pb = DraftModel("logit").fit(tr).predict(te)
        g = te[["season", "athlete_id", "name", "team_id", "grp", "pick_now", "drafted", "espn_ovr"]].join(pm).join(pb.add_prefix("base_"))
        rows.append(g)
        print(f"  prospects backtest {Y}: {int(g['drafted'].sum())} drafted of {len(g)}")
    gd = pd.concat(rows)
    S = success_rows(T)
    srows = []
    for Y in range(FIRST_TEST, int(S["season"].max()) + 1 if len(S) else FIRST_TEST):
        tr, te = S[S["season"] < Y], S[S["season"] == Y]
        if te.empty or te["success"].sum() == 0 or tr["success"].sum() < 20:
            continue
        pm = SuccessModel("glm").fit(tr).predict(te)
        pb = SuccessModel("base").fit(tr).predict(te)
        srows.append(te[["season", "athlete_id", "name", "team_id", "grp", "pick_now", "drafted", "success", "nfl_g_now"]]
                     .join(pm).join(pb.add_prefix("base_")))
    gs = pd.concat(srows) if srows else pd.DataFrame()
    return gd, gs


def _board_metrics(g: pd.DataFrame, score: str, espn: bool = False) -> dict:
    """Metrics of one board (higher score = earlier pick) over every test season, pooled."""
    out = {}
    s = g[score] if not espn else -g["espn_ovr"].fillna(9999)
    out["auc_drafted"] = _auc(g["drafted"], s)
    out["auc_first"] = _auc(g["pick_now"] <= FIRST_ROUND, s)
    rk = s.groupby(g["season"]).rank(ascending=False)
    dr = g["drafted"].to_numpy()
    out["spearman_pick"] = _spear(rk[dr], g.loc[dr, "pick_now"])
    hits, tops = [], []
    for _, x in g.assign(_s=s).groupby("season"):
        top = x.sort_values("_s", ascending=False).head(FIRST_ROUND)
        hits.append(int((top["pick_now"] <= FIRST_ROUND).sum()))
        tops.append(int(top["drafted"].sum()))
    out["first_round_hits"] = float(np.mean(hits))
    out["top32_drafted"] = float(np.mean(tops))
    return out


BLEND_W = [i / 10 for i in range(11)]          # the model's share of a blended board (0 = ESPN alone)


def blend_vs_espn(dr: pd.DataFrame) -> dict | None:
    """Does the model add anything to ESPN's final board? Each draft blends the two boards' ranks (among the drafted
    players ESPN ranked) with the model share that ordered the earlier drafts best, so the share never sees the draft
    it's graded on. Returns the pooled draft-order Spearman of the blend and of ESPN alone on the same drafts."""
    g = dr.assign(r_m=dr.groupby("season")["draft_value"].rank(ascending=False), r_e=dr.groupby("season")["espn_ovr"].rank())

    def order(x, w):
        return (w * x["r_m"] + (1 - w) * x["r_e"]).groupby(x["season"]).rank()
    seasons = sorted(g["season"].unique())
    rows = []
    for Y in seasons[2:]:                         # two earlier drafts at least to choose the share
        past = g[g["season"] < Y]
        w = max(BLEND_W, key=lambda w: _spear(order(past, w), past["pick_now"]))
        cur = g[g["season"] == Y]
        rows.append(cur.assign(_b=order(cur, w), _w=w))
    if not rows:
        return None
    t = pd.concat(rows)
    per = [(_spear(x["_b"], x["pick_now"]), _spear(x["r_e"], x["pick_now"])) for _, x in t.groupby("season")]
    return {"n": int(len(t)), "years": [int(t["season"].min()) + 1, int(t["season"].max()) + 1],
            "blend": _spear(t["_b"], t["pick_now"]), "espn": _spear(t["r_e"], t["pick_now"]),
            "share": float(t.groupby("season")["_w"].first().median()), "drafts": len(per),
            "wins": int(sum(b > e for b, e in per))}


def summarize(gd: pd.DataFrame, gs: pd.DataFrame) -> dict:
    # the ESPN comparison only on players ESPN ranked or who were drafted, so neither side is graded on players the
    # other never considered
    out = {"draft": {"years": [int(gd["season"].min()) + 1, int(gd["season"].max()) + 1], "n_rows": int(len(gd)),
                     "n_drafted": int(gd["drafted"].sum()),
                     "model": _board_metrics(gd, "draft_value"), "baseline": _board_metrics(gd, "base_draft_value"),
                     "model_ll": _ll(gd["drafted"], gd[K_ALL]), "baseline_ll": _ll(gd["drafted"], gd["base_" + K_ALL])}}
    cov = gd[gd["espn_ovr"].notna() & gd["drafted"]]
    if len(cov) > 100:
        dr = cov
        out["draft"]["vs_espn"] = {"n": int(len(dr)),
                                   "model": _spear(dr.groupby("season")["draft_value"].rank(ascending=False), dr["pick_now"]),
                                   "espn": _spear(dr["espn_ovr"], dr["pick_now"]),
                                   "years": [int(dr["season"].min()) + 1, int(dr["season"].max()) + 1],
                                   "blend": blend_vs_espn(dr)}
    ranked = gd[gd["espn_ovr"].notna()]
    if len(ranked) > 100:   # how much the model's board looks like ESPN's (among the players ESPN ranked)
        out["draft"]["agree_espn"] = _spear(ranked.groupby("season")["draft_value"].rank(ascending=False), ranked["espn_ovr"])
    # by position: how well the board orders each position's drafted players
    pos = {}
    for p, x in gd[gd["drafted"]].groupby("grp"):
        if len(x) >= 40:
            pos[p] = {"n": int(len(x)), "spearman": _spear(x.groupby("season")["draft_value"].rank(ascending=False), x["pick_now"]),
                      "auc_drafted": _auc(gd.loc[gd["grp"] == p, "drafted"], gd.loc[gd["grp"] == p, "draft_value"])}
    out["draft"]["by_pos"] = pos
    per = []
    for Y, x in gd.groupby("season"):
        m = _board_metrics(x, "draft_value")
        b = _board_metrics(x, "base_draft_value")
        e = x[x["espn_ovr"].notna() & x["drafted"]]
        per.append({"draft": int(Y) + 1, "n_drafted": int(x["drafted"].sum()), "auc": m["auc_drafted"], "auc_base": b["auc_drafted"],
                    "spearman": m["spearman_pick"], "spearman_base": b["spearman_pick"], "first_round_hits": m["first_round_hits"],
                    "spearman_espn": _spear(e["espn_ovr"], e["pick_now"]) if len(e) > 20 else None})
    out["draft"]["per_year"] = per
    if len(gs):
        d2 = gs[gs["drafted"]]
        out["success"] = {"years": [int(gs["season"].min()) + 1, int(gs["season"].max()) + 1], "n": int(len(gs)),
                          "n_success": int(gs["success"].sum()), "n_drafted": int(len(d2)), "success_g": SUCCESS_G, "window": WINDOW,
                          "model": {"auc_all": _auc(gs["success"], gs["p_success"]), "ll_all": _ll(gs["success"], gs["p_success"]),
                                    "auc_drafted": _auc(d2["success"], d2["p_success"]),
                                    "spearman_g_drafted": _spear(d2["exp_g"], d2["nfl_g_now"])},
                          "baseline": {"auc_all": _auc(gs["success"], gs["base_p_success"]), "ll_all": _ll(gs["success"], gs["base_p_success"]),
                                       "auc_drafted": _auc(d2["success"], d2["base_p_success"])},
                          "draft_slot": {"auc_drafted": _auc(d2["success"], -d2["pick_now"]),
                                         "spearman_g_drafted": _spear(-d2["pick_now"], d2["nfl_g_now"])}}
        bins = [0, 0.02, 0.05, 0.15, 0.3, 0.5, 1.01]
        # Platt map on the out-of-sample predictions (applied to the live P(NFL regular) only when it softens them)
        from sklearn.linear_model import LogisticRegression
        z = np.log(gs["p_success"].clip(1e-5, 1 - 1e-5) / (1 - gs["p_success"].clip(1e-5, 1 - 1e-5))).to_numpy()[:, None]
        pc = LogisticRegression(C=1e6).fit(z, gs["success"].astype(bool))
        out["success"]["platt"] = {"a": float(pc.intercept_[0]), "b": float(pc.coef_[0][0])}
        out["success"]["calibration"] = [
            {"lo": lo, "hi": min(hi, 1.0), "n": int(m.sum()), "pred": float(gs.loc[m, "p_success"].mean()), "obs": float(gs.loc[m, "success"].mean())}
            for lo, hi in zip(bins[:-1], bins[1:]) for m in [(gs["p_success"] >= lo) & (gs["p_success"] < hi)] if m.sum()]
    ly = int(gd["season"].max())
    last = gd[gd["season"] == ly].sort_values("draft_value", ascending=False).head(32)
    out["draft"]["last_draft"] = {"year": ly + 1, "board": [
        {"rank": i + 1, "name": r.name, "team_id": r.team_id, "pos": r.grp, K_FR: float(getattr(r, K_FR)),
         "pick": None if pd.isna(r.pick_now) else int(r.pick_now), "espn": None if pd.isna(r.espn_ovr) else int(r.espn_ovr)}
        for i, r in enumerate(last.itertuples())]}
    return out


def run_backtest(T) -> dict:
    gd, gs = backtest(T)
    S = summarize(gd, gs)
    BT_PATH.write_text(json.dumps(_clean(S), indent=1))
    from .model_cards import stamp
    stamp("prospects_backtest")
    return S


# ------------------------------------------------------------------ live board + site JSON
def _clean(x):
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, (np.bool_, bool)):
        return bool(x)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return None if not np.isfinite(x) else round(float(x), 4)
    if x is pd.NA or x is pd.NaT:
        return None
    return x


LABELS = {"age": "Age on draft day", "ht": "Height", "wt": "Weight", "bmi": "Build (BMI)", "cls": "Class", "n_seasons": "College seasons",
          "g": "Games", "team_net": "Team strength", "power": "Power-conference team", "fbs": "FBS team", "conf_net": "Conference strength",
          **{f"{c}_g": f"{n} per game" for c, n in zip(PER_G, ["Passing yards", "Passing TDs", "Interceptions thrown", "Carries",
                                                                  "Rushing yards", "Rushing TDs", "Catches", "Receiving yards", "Receiving TDs",
                                                                  "Tackles", "Solo tackles", "Sacks", "Tackles for loss", "Passes defensed",
                                                                  "Interceptions", "Forced fumbles", "Kick return yards", "Punt return yards",
                                                                  "Field goals", "Punting yards"])},
          "sh_tgt": "Share of team targets", "sh_rush": "Share of team carries", "sh_rec_yds": "Share of receiving yards",
          "sh_rec_td": "Share of receiving TDs", "sh_rush_yds": "Share of rushing yards", "sh_pass_yds": "Share of passing yards",
          "sh_tackles": "Share of team tackles", "sh_sacks": "Share of team sacks", "sh_tfl": "Share of tackles for loss",
          "sh_pd": "Share of passes defensed", "sh_ints": "Share of interceptions", "db_n_g": "Dropbacks per game", "db_val": "EPA per dropback",
          "db_imp": "Passing impact", "rush_n_g": "Runs per game", "rush_val": "EPA per run", "rush_imp": "Rushing impact",
          "tgt_n_g": "Targets per game", "tgt_val": "EPA per target", "tgt_imp": "Receiving impact", "ypa": "Yards per pass",
          "ypc": "Yards per carry", "ypr": "Yards per catch", "int_rate": "Interception rate", "best_imp": "Best EPA impact",
          "prev_best_imp": "Last season's EPA impact", "prev_sh_main": "Last season's main share", "car_g": "Career games",
          "car_sacks": "Career sacks", "car_tfl": "Career tackles for loss", "car_pd_ints": "Career passes defensed + INTs",
          "car_tds": "Career touchdowns", "sh_main": "Share of the team's main job", **{f"pos_{p}": f"Position: {p}" for p in GROUPS},
          "ped": "School's picks per draft (last 3)", "ped100": "School's top-100 picks per draft (last 3)", "ht_z": "Height for position",
          "wt_z": "Weight for position", "bmi_z": "Build for position", "main_g": "Main stat per game",
          "main_g_pct": "Main stat per game vs position", "sh_main_pct": "Main share vs position",
          "best_imp_pct": "EPA impact vs position", "prev_main_pct": "Last season's main stat vs position",
          "yrs_hs": "Years since high school", "ff_g": "Forced fumbles per game"}
COMP_COLS = ["ht", "wt", "age", "cls", "team_net", "power", "sh_main", "best_imp", "sh_tgt", "sh_rush", "sh_rec_yds", "sh_tackles",
             "sh_sacks", "sh_tfl", "sh_pd", "db_val", "ypc", "ypr"]


def comps(hist: pd.DataFrame, rows: pd.DataFrame, k: int = 3) -> list[list[dict]]:
    """Nearest drafted players at the same position (final season, standardized features)."""
    out = []
    H = hist.copy()
    mu, sd = H[COMP_COLS].mean(), H[COMP_COLS].std().replace(0, 1)
    for _, r in rows.iterrows():
        h = H[H["grp"] == r["grp"]]
        if h.empty:
            out.append([])
            continue
        A = ((h[COMP_COLS] - mu) / sd).fillna(0).to_numpy()
        b = ((r[COMP_COLS] - mu) / sd).fillna(0).to_numpy(float)
        idx = np.argsort(np.sqrt(((A - b) ** 2).sum(1)))[:k]
        out.append([{"name": h.iloc[i]["name"], "season": int(h.iloc[i]["season"]), "team_id": h.iloc[i]["team_id"],
                     "pick": int(h.iloc[i]["pick_now"]), "nfl_g": int(h.iloc[i]["nfl_g_now"]) if h.iloc[i]["mature"] else None}
                    for i in idx])
    return out


def _ht(x):
    return None if not np.isfinite(x or np.nan) else f"{int(x // 12)}'{int(round(x % 12))}\""


def train(T):
    dm = DraftModel("hgb").fit(draft_rows(T))
    sm = SuccessModel("glm").fit(success_rows(T))
    MODEL_PATH.write_bytes(pickle.dumps({"draft": dm, "success": sm}))
    from .model_cards import stamp
    stamp("prospects")
    return dm, sm


def publish(st: dict, write, key: dict, retrain: bool):
    """Build the table, (re)fit when asked or when no models exist, and write prospects.json for this season."""
    S = st["S_now"]
    T = build_table(st)
    if retrain or not BT_PATH.exists():
        run_backtest(T)
    if retrain or not MODEL_PATH.exists():
        dm, sm = train(T)
    else:
        m = pickle.loads(MODEL_PATH.read_bytes())
        dm, sm = m["draft"], m["success"]
    cur = T[(T["season"] == S)].copy()
    if cur.empty:
        return None
    cur = cur.join(dm.predict(cur)).join(sm.predict(cur))
    bt = json.loads(BT_PATH.read_text()) if BT_PATH.exists() else None
    platt = ((bt or {}).get("success") or {}).get("platt")
    if platt and platt["b"] <= 1:      # only ever soften: a slope above 1 would sharpen noise
        z = np.log(cur["p_success"].clip(1e-5, 1 - 1e-5) / (1 - cur["p_success"].clip(1e-5, 1 - 1e-5)))
        cur["p_success"] = 1 / (1 + np.exp(-(platt["a"] + platt["b"] * z)))
    cur["board"] = cur["draft_value"].rank(ascending=False, method="first").astype(int)
    cur["succ_rank"] = cur["p_success"].rank(ascending=False, method="first").astype(int)
    show = cur[(cur["board"] <= 400) | (cur["succ_rank"] <= 150)].sort_values("board")
    hist = T[T["final"] & T["drafted"]]
    cp = comps(hist, show)
    espn_rank = cur.dropna(subset=["espn_ovr"]).set_index("athlete_id")["espn_ovr"].to_dict()   # ESPN's list for next spring
    r_ = lambda v, d=3: None if v is None or (isinstance(v, float) and not np.isfinite(v)) else round(float(v), d)  # noqa: E731
    out_players = []
    for (_, r), c in zip(show.iterrows(), cp):
        out_players.append({
            "id": r.athlete_id, "name": r["name"], "team": key.get(r.team_id), "conf": r.conf, "pos": r.grp, "bio_pos": r.bio_pos,
            "cls": {1: "Fr", 2: "So", 3: "Jr", 4: "Sr", 5: "Gr", 6: "Gr"}.get(int(r.cls)) if np.isfinite(r.cls) else None,
            "age": r_(r.age, 1), "ht": _ht(r.ht), "wt": r_(r.wt, 0), "g": int(r.g),
            "stats": {k: r_(r[k], 1) for k in ("pass_yds", "pass_td", "pass_int", "rush_yds", "rush_td", "rec", "rec_yds", "rec_td",
                                                  "tackles", "sacks", "tfl", "pd", "ints") if np.isfinite(r[k] if r[k] is not None else np.nan) and r[k]},
            "sh_main": r_(r.sh_main), "best_imp": r_(r.best_imp, 2), "team_net": r_(r.team_net, 1),
            "eligible": bool(r.eligible), "elig_draft": int(r.rec_class + 3) if not r.eligible and np.isfinite(r.rec_class) else None,
            "board": int(r.board), "succ_rank": int(r.succ_rank), "draft_value": r_(r.draft_value, 4),
            **{f"p{k}": r_(r[f"p{k}"], 4) for k in THRESHOLDS}, "p_success": r_(r.p_success, 4), "exp_g": r_(r.exp_g, 1),
            "espn": int(espn_rank[r.athlete_id]) if r.athlete_id in espn_rank and espn_rank[r.athlete_id] else None,
            "comps": [{**x, "team": key.get(x.pop("team_id")) or ""} for x in c]})
    if bt and bt.get("draft", {}).get("last_draft"):
        for x in bt["draft"]["last_draft"]["board"]:
            x["team"] = key.get(x.get("team_id")) or x.get("team")
    slots = {}
    H = T[T["final"] & T["drafted"] & T["mature"]]
    for lo, hi in ((1, 10), (11, 32), (33, 100), (101, 300)):
        x = H[H["pick_now"].between(lo, hi)]
        if len(x):
            slots[f"{lo}-{min(hi, 262)}"] = {"n": int(len(x)), "success": float(x["success"].mean()), "median_g": float(x["nfl_g_now"].median())}
    coef = sm.coefficients()
    D, SR = draft_rows(T), success_rows(T)
    out = {"season": S, "draft_year": S + 1, "n_players": int(len(cur)), "thresholds": list(THRESHOLDS),
           "success_g": SUCCESS_G, "window": WINDOW,
           "train": {"draft_years": [int(D["season"].min()) + 1, int(D["season"].max()) + 1], "n_draft_rows": int(len(D)),
                     "success_classes": [int(SR["season"].min()) + 1, int(SR["season"].max()) + 1] if len(SR) else None},
           "by_slot": slots, "espn_listed": int(len(espn_rank)),
           "drivers": {"up": [{"f": LABELS.get(k, k), "w": round(float(v), 3)} for k, v in coef.tail(8)[::-1].items()],
                       "down": [{"f": LABELS.get(k, k), "w": round(float(v), 3)} for k, v in coef.head(6).items()]},
           "backtest": bt, "players": out_players}
    write("prospects.json", out)
    return out
