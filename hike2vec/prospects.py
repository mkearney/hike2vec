"""NFL prospect models for college football: where players will be drafted, and who sticks in the NFL.

Data (free, public, all ESPN; draft.py):
* Every college player-season since 2008 from the box scores, stats pages, and play-by-play this site already builds:
  per-game production, shares of the team's production (targets, rushes, receiving yards, tackles, sacks, passes
  defensed), EPA per play by role with the opponent taken out, the team's strength and level, and last season's numbers.
* College bios: position, and listed height and weight. ESPN shows only today's version. It has a birth date for most
  players who turned pro and almost nobody else, and class counts back from the last season on file, so both would tell
  a model who got drafted. Neither is an input. Experience is counted from the seasons themselves.
* NFL drafts 2009-2026 (the label) and every prospect ESPN listed each year with its pre-draft overall rank (a
  benchmark, never a model input). ESPN mostly uses one athlete id in college and the NFL, and its bios link the rest.
* NFL careers from the NFL side of this site: games with a box-score line in a player's first four NFL seasons.

Labels
* pick_now: the pick a player went at in the draft right after a season (draft year = season + 1). Earlier seasons of
  a future pick count as "not drafted this year", as do players who returned to school.
* NFL regular: a box-score line in at least half of the team's regular-season games over the first four NFL seasons
  (SUCCESS_G of 68). The four seasons start the year a player was drafted, or the fall after their last college season.
  Players who never reach the NFL count as zero games.

Offensive linemen have no individual box-score stats in public data, so they aren't on the board. Everything a model
sees is knowable at the time: a season's per-game rates and shares work the same for a finished season and one that
is still going. A stat ESPN didn't keep is blank, not zero.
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
NFL_OUT = HIST / "nfl_games.parquet"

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
         "sacks", "pd", "ints", "ff", "kr_yds", "pr_yds", "fgm", "punt_yds"]
SHARE = {"sh_tgt": "tgt_n", "sh_rush": "rush_att", "sh_rec_yds": "rec_yds", "sh_rec_td": "rec_td", "sh_rush_yds": "rush_yds",
         "sh_pass_yds": "pass_yds", "sh_tackles": "tackles", "sh_sacks": "sacks", "sh_pd": "pd", "sh_ints": "ints"}
FEATURES = (["ht", "wt", "bmi", "yrs_seen", "n_seasons", "g_share", "team_net", "power", "fbs", "conf_net"]
            + [f"{c}_g" for c in PER_G] + list(SHARE)
            + ["db_n_g", "db_val", "db_imp", "rush_n_g", "rush_val", "rush_imp", "tgt_n_g", "tgt_val", "tgt_imp",
               "ypa", "ypc", "ypr", "int_rate", "best_imp", "prev_best_imp", "prev_sh_main", "car_g",
               "car_sacks", "car_ints", "car_tds", "sh_main",
               "ped", "ped100", "ht_z", "wt_z", "bmi_z", "main_g", "main_g_pct", "sh_main_pct", "best_imp_pct", "prev_main_pct",
               "yrs_hs"]
            + [f"pos_{p}" for p in GROUPS])
BASE_COLS = ["pos_QB", "pos_RB", "pos_WR", "pos_TE", "pos_DL", "pos_LB", "pos_DB", "wt", "power", "n_seasons", "team_net"]


# ------------------------------------------------------------------ the table
def _draft_day(season: int) -> pd.Timestamp:
    return pd.Timestamp(dt.date(season + 1, 4, 25), tz="UTC")


def _power(conf: str | None, season: int, team: str) -> bool:
    return bool(conf in POWER or (conf == "Pac-12" and season <= 2023) or (conf == "Big East" and season <= 2012)
                or team == NOTRE_DAME)


def nfl_games() -> pd.DataFrame:
    """Regular-season games with a box-score line, per NFL player and finished season (nfl_id, season, g): from the NFL
    side's box scores when the NFL cache is on disk, else the committed copy. A season still going isn't in it, since
    nobody has had all 17 games yet."""
    files = sorted((ROOT / "data" / "nfl" / "processed").glob("players_*.parquet"))
    if not files:
        return pd.read_parquet(NFL_OUT) if NFL_OUT.exists() else pd.DataFrame(columns=["nfl_id", "season", "g"])
    box = pd.concat([pd.read_parquet(f, columns=["athlete_id", "event_id", "season", "stype"]) for f in files])
    done = box.loc[box["stype"] == 3, "season"].max()                      # the playoffs have started
    box = box[(box["stype"] == 2) & (box["season"] <= done)].drop_duplicates(["athlete_id", "event_id"])
    out = box.groupby(["athlete_id", "season"]).size().rename("g").reset_index().rename(columns={"athlete_id": "nfl_id"})
    out["nfl_id"] = out["nfl_id"].astype(str)
    out.to_parquet(NFL_OUT, index=False)
    return out


def nfl_careers(P: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    """Games in the first four NFL seasons (``nfl_g``) for every college player in P (athlete_id, nfl_id, start: the
    first NFL season the player could play), and whether those four seasons are over (``mature``)."""
    x = games.merge(P, on="nfl_id")
    x = x[(x["season"] >= x["start"]) & (x["season"] < x["start"] + WINDOW)]
    out = P[["athlete_id", "start"]].merge(x.groupby("athlete_id")["g"].sum().rename("nfl_g").reset_index(), on="athlete_id", how="left")
    out["nfl_g"] = out["nfl_g"].fillna(0.0)
    out["mature"] = out["start"] + WINDOW - 1 <= (games["season"].max() if len(games) else 0)
    return out


def _nk(x) -> str:
    import re
    return re.sub(r"[^a-z]", "", re.sub(r"\b(jr|sr|ii|iii|iv|v)\b\.?", "", str(x).lower()))


def attach_class(T: pd.DataFrame, refresh: bool = False) -> pd.DataFrame:
    """Each player's high-school recruiting class (ESPN): by athlete id where ESPN links it, else by name, a class
    up to two years before the player's first college season, and position group, only when exactly one recruit fits. The
    name and position are the ones from that first season, so nothing later can change the match. A player is draft-eligible
    three years after the recruit's class (the NFL's rule); yrs_hs counts the years since."""
    R = draft.recruits(range(draft.FIRST_CLASS, int(T["season"].max()) + 1), refresh_last=refresh).copy()
    R["rgrp"] = R["rec_pos"].map(POS_GROUP)
    first = T.groupby("athlete_id").agg(s0=("first_seen", "min"), name=("name", "first"), grp=("grp", "first")).reset_index()
    R["rec_grade"] = pd.to_numeric(R["rec_grade"], errors="coerce").where(lambda g: g > 0)
    by_id = R.dropna(subset=["athlete_id"]).sort_values("class").drop_duplicates("athlete_id").rename(columns={"class": "rec_class"})
    hit = first.merge(by_id[["athlete_id", "rec_class", "rec_grade"]], on="athlete_id")
    rest = first[~first["athlete_id"].isin(by_id["athlete_id"])].assign(nk=lambda d: d["name"].map(_nk))
    R["nk"] = R["rec_name"].map(_nk)
    m = rest.merge(R[["nk", "class", "rgrp", "rec_grade"]], on="nk")
    m = m[(m["class"] >= m["s0"] - 2) & (m["class"] <= m["s0"]) & (m["s0"] > FIRST_SEASON)]   # 2008: may be mid-career
    m = m[(m["rgrp"] == m["grp"]) | (m.groupby("athlete_id")["nk"].transform("size") == 1)]
    m = m[m.groupby("athlete_id")["nk"].transform("size") == 1].rename(columns={"class": "rec_class"})
    rc = pd.concat([hit, m], ignore_index=True)[["athlete_id", "rec_class", "rec_grade"]]
    T = T.drop(columns=[c for c in ("rec_class", "rec_grade") if c in T]).merge(rc, on="athlete_id", how="left")
    T["yrs_hs"] = T["season"] - T["rec_class"] + 1                  # 3 = third college season: first eligible
    T["eligible"] = ~(T["yrs_hs"] < 3)
    return T


# A team's total per game under this means ESPN didn't keep the stat for that team that season, so it's unknown, not
# zero: the FCS before 2022, passes defensed before 2016, and tackles for loss from 2016 until the box scores had them.
# Real teams run about 65 tackles, 3 passes defensed, and 5 tackles for loss a game.
KNOWN = {"tackles": 30.0, "pd": 0.75, "tfl": 2.0}
DEF = ["tackles", "solo", "sacks", "tfl", "pd", "ints", "ff"]
DEFENDERS = {"DL", "LB", "DB"}


def _team_games(G: pd.DataFrame) -> pd.Series:
    return pd.concat([G[["season", s]].rename(columns={s: "team_id"}) for s in ("home_id", "away_id")]).groupby(["season", "team_id"]).size().rename("team_g")


def _add_defense(allp: pd.DataFrame, box: pd.DataFrame, st: dict, seasons, teams) -> pd.DataFrame:
    """Defensive season totals. The box scores list a team's defenders in every game only since 2024 in the FBS and 2026
    in the FCS. Before that they name a few (whoever had an interception or a return), so those seasons come from
    ESPN's stats pages (draft.season_defense), along with a row for every defender the box scores never list. Stats
    ESPN didn't keep are blank (``KNOWN``).

    ``team_g`` is the team's games. ``g`` is the player's own, and it's blank for a defender whose box scores
    don't list them: they played most of the season, and the box scores would say one or two games."""
    k, tk = ["athlete_id", "season"], ["season", "team_id"]
    tg = _team_games(st["G"])
    b = box[box["cats"].fillna("").str.contains("defensive")]
    full = (b.groupby(tk + ["event_id"])["athlete_id"].nunique() >= 15).groupby(tk).sum()
    full = set((full / tg.reindex(full.index)).loc[lambda r: r >= 0.9].index)         # listed in the box all season
    DF = draft.defense(seasons, refresh_last=st.get("mode") != "publish")
    DF = DF[DF["team_id"].isin(teams)].drop_duplicates(k)
    new = DF[~pd.MultiIndex.from_frame(DF[k]).isin(pd.MultiIndex.from_frame(allp[k]))]
    allp = pd.concat([allp, new[k + ["team_id", "name"]]], ignore_index=True)
    allp = allp.merge(DF[k + DEF + ["stat_pos"]].rename(columns={c: c + "_page" for c in DEF}), on=k, how="left")
    allp = allp.join(tg, on=tk)
    allp = allp[allp["team_g"].notna()].copy()
    inbox = pd.MultiIndex.from_frame(allp[tk]).isin(full)
    for c in DEF:
        own = allp[c] if c in allp else pd.Series(np.nan, index=allp.index)
        page = allp[c + "_page"]
        allp[c] = np.where(inbox, own.fillna(page), page.fillna(own))
    tot = allp.groupby(tk)[list(KNOWN)].transform("sum").div(allp["team_g"], axis=0)
    for c, least in KNOWN.items():
        no = tot[c] < least
        allp.loc[no, [c, "solo", "sacks", "ff"] if c == "tackles" else c] = np.nan
        allp[f"{c}_known"] = ~no
    offense = allp[["pass_att", "rush_att", "rec"]].fillna(0).sum(axis=1)
    defender = allp["stat_pos"].map(POS_GROUP).isin(DEFENDERS) | ((allp["tackles"] >= 10) & (allp["tackles"] > offense))
    allp.loc[defender & ~inbox, "g"] = np.nan
    return allp.drop(columns=[c + "_page" for c in DEF])


def build_table(st: dict) -> pd.DataFrame:
    """One row per college player-season (players with real production), with features and labels. A row's features come
    from that season and earlier ones only (tests/test_prospects.py)."""
    from .parse import load
    S_now = st["S_now"]
    seasons = range(FIRST_SEASON, S_now + 1)
    box = load("players", seasons)
    teams = set(st["G"]["home_id"]) | set(st["G"]["away_id"])
    box = box[box["team_id"].isin(teams)]
    rep = st["rep"] if "rep" in st else players.role_epa(st["P"], defense=st["finals"], members=st["members"])
    allp = pd.concat([players.season_table(box, rep, s).assign(season=s) for s in seasons], ignore_index=True)
    allp = _add_defense(allp, box, st, seasons, teams)
    allp["first_seen"] = allp.groupby("athlete_id")["season"].transform("min")
    T = allp[allp["g"].fillna(allp["team_g"]) >= 3].copy()
    z = lambda c: T[c].fillna(0)  # noqa: E731
    act = ((z("pass_att") >= 20) | (z("rush_att") >= 15) | (z("rec") >= 5) | (z("tackles") >= 10) | (z("sacks") >= 1)
           | (z("ints") >= 1) | (z("pd") >= 2) | (z("fga") >= 3) | (z("punts") >= 10))
    T = T[act].copy()
    # team totals for shares (every player on the team that season, not just the ones kept)
    tt = allp.groupby(["season", "team_id"])[list(set(SHARE.values()))].sum(min_count=1).add_prefix("team_")
    T = T.join(tt, on=["season", "team_id"])
    kept = {c: T["pd_known" if c == "pd" else "tackles_known"] for c in DEF if c != "ints"}
    known = lambda v, c: v.where(kept[c]) if c in kept else v  # noqa: E731
    for k, c in SHARE.items():
        T[k] = known((T[c].fillna(0) / T[f"team_{c}"].replace(0, np.nan)).clip(0, 1), c)
    # defense per team game, everything else per game played: the box scores didn't always say which games a defender played
    gp = T["g"].fillna(T["team_g"]).clip(lower=1)
    T["g_share"] = (T["g"] / T["team_g"]).clip(upper=1)
    for c in PER_G:
        T[f"{c}_g"] = known(T[c].fillna(0) / (T["team_g"] if c in DEF else gp), c)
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
    # bios: ESPN shows only today's, so a past season's position and size are the ones listed later (draft.as_listed).
    # Those barely move. Class does, and birth dates are only there for players who turned pro, so neither is modeled.
    B = draft.bios(T["athlete_id"].unique(), S_now, active=T.loc[T["season"] == S_now, "athlete_id"])
    pro_ids = B.dropna(subset=["pro_id"]).drop_duplicates("athlete_id", keep="last").set_index("athlete_id")["pro_id"].to_dict()
    listed = draft.as_listed(T, B, ["pos", "ht", "wt", "exp_years"])
    T["bio_pos"], T["ht"], T["wt_listed"] = listed["pos"], listed["ht"].astype(float), listed["wt"].astype(float)
    T["cls"] = (listed["exp_years"].astype(float) + T["season"] - listed["listed"].astype(float)).clip(1, 6)      # shown, not modeled
    T["grp"] = T["bio_pos"].map(POS_GROUP).fillna(T["stat_pos"].map(POS_GROUP))
    fallback = np.select(
        [z("db_n") > 30, z("rush_n") > z("tgt_n") + 10, z("tgt_n") > 10, z("fga") + z("punts") > 0,
         z("pd") + z("ints") > z("sacks")],
        ["QB", "RB", "WR", "ST", "DB"], "LB")       # position from the player's stats, when ESPN has no bio
    T["grp"] = T["grp"].fillna(pd.Series(fallback, index=T.index))
    T = T[T["grp"] != "OL"].copy()
    for p in GROUPS:
        T[f"pos_{p}"] = (T["grp"] == p).astype(float)
    # to the nearest five pounds: colleges round weights that way and the NFL doesn't, so the last digit gives a pro away
    T["wt"] = 5 * (T["wt_listed"] / 5).round()
    T["bmi"] = 703 * T["wt"] / T["ht"] ** 2
    # experience: seasons with real production, and years since the first one with any stat (unknown for 2008's players)
    T = T.sort_values(["athlete_id", "season"])
    T["n_seasons"] = T.groupby("athlete_id").cumcount() + 1
    T["yrs_seen"] = (T["season"] - T["first_seen"] + 1).where(T["first_seen"] > FIRST_SEASON)
    T["last"] = T.groupby("athlete_id")["season"].transform("max")
    # the main job's share (targets, rushes, tackles or sacks, by position) and last season's numbers
    main = {"QB": "sh_pass_yds", "RB": "sh_rush", "WR": "sh_tgt", "TE": "sh_tgt", "DL": "sh_sacks", "LB": "sh_tackles", "DB": "sh_pd", "ST": "sh_tackles"}
    T["sh_main"] = [r[main[g]] if g in main else np.nan for r, g in zip(T[list(set(main.values()))].to_dict("records"), T["grp"])]
    g = T.groupby("athlete_id")
    T["prev_best_imp"] = g["best_imp"].shift(1)
    T["prev_sh_main"] = g["sh_main"].shift(1)
    T["car_g"] = T["g"].fillna(T["team_g"]).groupby(T["athlete_id"]).cumsum()
    T["car_sacks"] = z("sacks").groupby(T["athlete_id"]).cumsum()
    T["car_ints"] = z("ints").groupby(T["athlete_id"]).cumsum()
    T["car_tds"] = (z("pass_td") + z("rush_td") + z("rec_td")).groupby(T["athlete_id"]).cumsum()
    # labels: the draft right after this season, ESPN's pre-draft board (benchmark), NFL careers
    D = draft.drafts(range(draft.FIRST_DRAFT, S_now + 2), refresh_last=st.get("mode") != "publish")
    D = D.dropna(subset=["athlete_id"]).sort_values("year").drop_duplicates(["athlete_id", "year"])
    D["season"] = D["year"] - 1
    T = T.merge(D[["athlete_id", "season", "overall", "round", "espn_ovr", "espn_grade", "pos"]].rename(columns={"pos": "draft_pos"}),
                on=["athlete_id", "season"], how="left")
    T["pick_now"] = T["overall"]
    T["drafted"] = T["pick_now"].notna()
    # a career starts the year the player was picked, else the last year ESPN listed the player, else right after college.
    # The NFL id comes from the draft record, else the bio's link to the player's NFL profile, else it's the same number.
    picked = (D.assign(_d=D["overall"].notna()).sort_values(["_d", "year"]).drop_duplicates("athlete_id", keep="last")
              [["athlete_id", "year", "nfl_id"]].rename(columns={"year": "draft_year"}))
    T = T.merge(picked, on="athlete_id", how="left")
    T["nfl_id"] = T["nfl_id"].fillna(T["athlete_id"].map(pro_ids)).fillna(T["athlete_id"])
    T["start"] = T["draft_year"].where(T["draft_year"] > T["last"], T["last"] + 1)
    T = T.merge(nfl_careers(T.drop_duplicates("athlete_id")[["athlete_id", "nfl_id", "start"]], nfl_games()).drop(columns="start"),
                on="athlete_id", how="left")
    T = _relative(T)
    T = attach_class(T, refresh=st.get("mode") != "publish")
    T["final"] = T["season"] == T["last"]
    T["success"] = T["final"] & (T["nfl_g"] >= SUCCESS_G)
    T["nfl_g_now"] = np.where(T["final"], T["nfl_g"], 0.0)
    return T.reset_index(drop=True)


def _relative(T: pd.DataFrame) -> pd.DataFrame:
    """Features relative to peers: the school's recent draft history, size against the position, and production
    against the position that season."""
    dr = T[T["drafted"]].groupby(["team_id", "season"]).agg(n=("drafted", "size"), n100=("pick_now", lambda x: (x <= 100).sum()))
    have = set(T.loc[T["drafted"], "season"])
    keys = T[["team_id", "season"]].drop_duplicates()
    ped = []
    for k in (1, 2, 3):          # picks a draft from this school, over the last three drafts before this season ended
        x = keys.assign(season=keys["season"] - k)
        ped.append(x.join(dr, on=["team_id", "season"])[["n", "n100"]].fillna(0).where(x["season"].isin(have)).to_numpy())
    with np.errstate(invalid="ignore"):
        n = np.isfinite(ped).sum(axis=0)
        pv = np.where(n > 0, np.nansum(ped, axis=0) / np.maximum(n, 1), np.nan)
    keys = keys.assign(ped=pv[:, 0], ped100=pv[:, 1])
    T = T.drop(columns=[c for c in ("ped", "ped100") if c in T]).merge(keys, on=["team_id", "season"], how="left")
    for c in ("ht", "wt", "bmi"):
        g = T.groupby(["season", "grp"])[c]
        T[c + "_z"] = (T[c] - g.transform("mean")) / g.transform("std")
    z = lambda c: T[c].fillna(0)  # noqa: E731
    main = {"QB": z("pass_yds_g"), "RB": z("rush_yds_g"), "WR": z("rec_yds_g"), "TE": z("rec_yds_g"), "LB": T["tackles_g"],
            "DL": T["sacks_g"], "DB": T["pd_g"] + 2 * T["ints_g"], "ST": z("fgm_g")}
    T["main_g"] = np.nan
    for p, v in main.items():
        m = T["grp"] == p
        T.loc[m, "main_g"] = v[m]
    for c in ("main_g", "sh_main", "best_imp"):
        T[c + "_pct"] = T.groupby(["season", "fbs", "grp"])[c].rank(pct=True)
    T["prev_main_pct"] = T.sort_values("season").groupby("athlete_id")["main_g_pct"].shift(1)
    return T


# ------------------------------------------------------------------ models
def _glm(*est):
    """Blanks filled with the median, every column standardized, then the linear model, if one is given."""
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), *est)


def _odds(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def _prob(z):
    return 1 / (1 + np.exp(-z))


class _Mix:
    """Gradient-boosted trees averaged with a ridge regression on the same inputs, ``w`` of it the ridge. Trees pick up what
    matters at one position and not another. The ridge is steadier, with a few hundred drafted players to learn from.
    The mix beats either one in the backtest. Chances average as log odds. A "share" is a number from 0 to 1, fit like a chance
    that came true that share of the time, so it can't pass 1. The settings are the ones a search that only saw earlier
    seasons picked (research/prospect_audit/settings.py)."""

    def __init__(self, kind: str, trees: dict, linear, w: float):
        self.kind, self.trees, self.linear, self.w = kind, trees, linear, w

    def fit(self, X, y):
        from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
        kw = {"max_features": 0.3, "random_state": 0, "early_stopping": False, **self.trees}
        self.cols = [c for c in X if X[c].nunique() > 1]       # a constant column breaks the trees' binning
        X, y, w = X[self.cols], np.asarray(y), None
        self.scale = _glm()
        Z = self.scale.fit_transform(X)
        if self.kind == "share":                               # a yes and a no for each row, weighted by the share
            some = np.flatnonzero(y > 0)
            k, w = np.r_[np.arange(len(y)), some], np.r_[1 - y, y[some]]
            X, Z, y = X.iloc[k], Z[k], np.r_[np.zeros(len(y), int), np.ones(len(some), int)]
        make = HistGradientBoostingRegressor if self.kind == "value" else HistGradientBoostingClassifier
        self.t = make(**kw).fit(X, y, sample_weight=w)
        self.l = self.linear.fit(Z, y, sample_weight=w)
        return self

    def predict(self, X):
        X = X[self.cols]
        Z = self.scale.transform(X)
        if self.kind == "value":
            return (1 - self.w) * self.t.predict(X) + self.w * self.l.predict(Z)
        return _prob((1 - self.w) * _odds(self.t.predict_proba(X)[:, 1]) + self.w * _odds(self.l.predict_proba(Z)[:, 1]))


def _drafted_model():
    from sklearn.linear_model import LogisticRegression
    return _Mix("chance", dict(max_iter=400, learning_rate=0.02, max_leaf_nodes=31, min_samples_leaf=200, l2_regularization=1.0),
                LogisticRegression(C=0.05, max_iter=4000), 0.3)


def _pick_model():
    from sklearn.linear_model import Ridge
    return _Mix("value", dict(max_iter=300, learning_rate=0.02, max_leaf_nodes=8, min_samples_leaf=20, l2_regularization=2.0),
                Ridge(alpha=200.0), 0.3)


REGULAR_TREES = dict(max_iter=400, learning_rate=0.03, max_leaf_nodes=7, min_samples_leaf=40, l2_regularization=5.0)


def _hold_total(p, season, total):
    """Shift every player's log odds in a season by one number, so the season's chances add up to ``total``, the number of
    players a draft usually takes. Every draft has about the same number of picks, however many good players stay in school."""
    from scipy.optimize import brentq
    p, out = np.asarray(p, float), np.zeros(len(p))
    for s in pd.unique(season):
        m = (np.asarray(season) == s) & (p > 0)
        if m.sum() > 2 * total:
            z = _odds(p[m])
            out[m] = _prob(z + brentq(lambda d: _prob(z + d).sum() - total, -12, 12))
        else:                        # too few players to be a season
            out[m] = p[m]
    return out


def draft_rows(T):
    return T[T["season"] < current_season()]


def success_rows(T):
    """Final college seasons whose NFL window is complete (the draft-time view)."""
    return T[T["mature"] & T["final"]]


N_PICKS = 262
PICKS = np.arange(1, N_PICKS + 1)


def _pick_score(k):
    """A pick on a bell curve: the average pick is 0, about pick 42 is 1, and pick 6 is 2. Drafted players' picks are spread
    evenly over the draft, so this makes them normal, and a normal error around the forecast fits both ends."""
    from scipy.stats import norm
    return norm.ppf(1 - (np.asarray(k, float) - 0.5) / N_PICKS)


class DraftModel:
    """Two stages ("mix"): P(drafted in the next draft), held to the usual number of picks, and, learned from drafted
    players only, where a player goes if drafted (``_pick_score``, with a normal error whose spread comes from the
    training residuals). Together they give P(pick <= k) for every k and the board's draft score. The second stage sees
    only drafted players, so it spends all its capacity on order. "logit" is the simple-scout baseline: logistic and
    linear models on position, weight, college seasons, power-conference team and team strength."""

    def __init__(self, kind="mix"):
        self.kind = kind

    def fit(self, D):
        from sklearn.linear_model import LogisticRegression, Ridge
        if "eligible" in D:            # players too few years out of high school can't be drafted: not a lesson to learn
            D = D[D["eligible"]]
        cols = FEATURES if self.kind == "mix" else BASE_COLS
        self.cols = [c for c in cols if D[c].nunique() > 1]    # a constant column breaks the binning
        y = D["drafted"].to_numpy(bool)
        dd = D[y]
        yv = _pick_score(dd["pick_now"])
        self.total = float(y.sum() / D["season"].nunique()) if "season" in D else None     # players a draft takes
        if self.kind == "mix":
            make_c, make_r = _drafted_model, _pick_model
        else:
            make_c = lambda: _glm(LogisticRegression(C=0.5, max_iter=3000))  # noqa: E731
            make_r = lambda: _glm(Ridge(alpha=10.0))  # noqa: E731
        self.c = make_c().fit(D[self.cols], y)
        self.r = make_r().fit(dd[self.cols], yv)
        # the spread of where a drafted player goes around the prediction, from 5-fold out-of-fold residuals
        fold = np.arange(len(dd)) % 5
        oof = np.zeros(len(dd))
        for f in range(5):
            m = fold == f
            oof[m] = make_r().fit(dd[self.cols][~m], yv[~m]).predict(dd[self.cols][m])
        self.sd = float(np.std(yv - oof))
        return self

    def predict(self, D) -> pd.DataFrame:
        from scipy.stats import norm
        out = pd.DataFrame(index=D.index)
        p = self.c.predict(D[self.cols]) if self.kind == "mix" else self.c.predict_proba(D[self.cols])[:, 1]
        if "eligible" in D:
            p = p * D["eligible"].to_numpy(float)
        if self.kind == "mix" and self.total and "season" in D:
            p = _hold_total(p, D["season"].to_numpy(), self.total)
        mu = self.r.predict(D[self.cols])
        # P(pick <= k) for every k, given the player is drafted
        cdf = 1 - norm.cdf((_pick_score(PICKS[:-1] + 0.5)[None, :] - mu[:, None]) / self.sd)
        cdf = np.c_[cdf, np.ones(len(D))]
        for k in THRESHOLDS:
            out[f"p{k}"] = p * cdf[:, min(k, N_PICKS) - 1]
        # the board's order: the average of 262 / pick, counting zero when the player isn't drafted. The first pick is worth
        # twice the second and ten times the tenth, so where a player would go counts about as much as whether they go.
        out["draft_value"] = p * (np.diff(cdf, axis=1, prepend=0) @ (N_PICKS / PICKS))
        out["mu"] = mu
        return out


class SuccessModel:
    """P(NFL regular) and expected NFL games from college features, at a player's final college season."""

    def __init__(self, kind="mix"):
        self.kind = kind

    def fit(self, D):
        from sklearn.linear_model import LogisticRegression
        cols = FEATURES if self.kind == "mix" else BASE_COLS
        self.cols = [c for c in cols if D[c].nunique() > 1]
        y = D["success"].to_numpy(bool)
        if self.kind == "mix":
            self.s = _Mix("chance", REGULAR_TREES, LogisticRegression(C=0.005, max_iter=4000), 0.5).fit(D[self.cols], y)
            share = (D["nfl_g_now"].to_numpy(float) / (17 * WINDOW)).clip(0, 1)
            self.r = _Mix("share", REGULAR_TREES, LogisticRegression(C=0.003, max_iter=4000), 0.5).fit(D[self.cols], share)
        else:
            self.s = _glm(LogisticRegression(C=0.05, max_iter=4000)).fit(D[self.cols], y)
        return self

    def predict(self, D) -> pd.DataFrame:
        out = pd.DataFrame(index=D.index)
        if self.kind == "mix":
            out["p_success"] = self.s.predict(D[self.cols])
            out["exp_g"] = 17 * WINDOW * self.r.predict(D[self.cols])
        else:
            out["p_success"] = self.s.predict_proba(D[self.cols])[:, 1]
        return out

    def coefficients(self) -> pd.Series:
        """The ridge half's weights, on standardized inputs."""
        return pd.Series(self.s.l.coef_[0], index=self.s.cols).sort_values()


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
    pre-draft overall rank is the expert benchmark (never an input); a simple-scout logistic is the baseline. The NFL
    regular model learns only from classes whose first four NFL seasons were over by that draft, as it does for real, and
    its test starts once there are three of them."""
    D = draft_rows(T)
    rows = []
    for Y in range(FIRST_TEST, current_season()):
        tr, te = D[D["season"] < Y], D[D["season"] == Y]
        if te.empty or te["drafted"].sum() == 0:
            continue
        pm = DraftModel("mix").fit(tr).predict(te)
        pb = DraftModel("logit").fit(tr).predict(te)
        g = te[["season", "athlete_id", "name", "team_id", "grp", "pick_now", "drafted", "espn_ovr"]].join(pm).join(pb.add_prefix("base_"))
        rows.append(g)
        print(f"  prospects backtest {Y}: {int(g['drafted'].sum())} drafted of {len(g)}")
    gd = pd.concat(rows)
    S = success_rows(T)
    srows = []
    for Y in range(FIRST_TEST, int(S["season"].max()) + 1 if len(S) else FIRST_TEST):
        tr, te = S[S["season"] <= Y - WINDOW], S[S["season"] == Y]
        if te.empty or te["success"].sum() == 0 or tr["season"].nunique() < 3:
            continue
        pm = SuccessModel("mix").fit(tr).predict(te)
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


LABELS = {"ht": "Height", "wt": "Weight", "bmi": "Build (BMI)", "yrs_seen": "Years in college", "n_seasons": "Seasons played",
          "g_share": "Share of the team's games", "team_net": "Team strength", "power": "Power-conference team", "fbs": "FBS team",
          "conf_net": "Conference strength",
          "pass_yds_g": "Passing yards per game", "pass_td_g": "Passing TDs per game", "pass_int_g": "Interceptions thrown per game",
          "rush_att_g": "Carries per game", "rush_yds_g": "Rushing yards per game", "rush_td_g": "Rushing TDs per game",
          "rec_g": "Catches per game", "rec_yds_g": "Receiving yards per game", "rec_td_g": "Receiving TDs per game",
          "tackles_g": "Tackles per game", "sacks_g": "Sacks per game", "pd_g": "Passes defensed per game",
          "ints_g": "Interceptions per game", "ff_g": "Forced fumbles per game", "kr_yds_g": "Kick return yards per game",
          "pr_yds_g": "Punt return yards per game", "fgm_g": "Field goals per game", "punt_yds_g": "Punting yards per game",
          "sh_tgt": "Share of team targets", "sh_rush": "Share of team carries", "sh_rec_yds": "Share of receiving yards",
          "sh_rec_td": "Share of receiving TDs", "sh_rush_yds": "Share of rushing yards", "sh_pass_yds": "Share of passing yards",
          "sh_tackles": "Share of team tackles", "sh_sacks": "Share of team sacks", "sh_pd": "Share of passes defensed",
          "sh_ints": "Share of interceptions", "db_n_g": "Dropbacks per game", "db_val": "EPA per dropback",
          "db_imp": "Passing impact", "rush_n_g": "Runs per game", "rush_val": "EPA per run", "rush_imp": "Rushing impact",
          "tgt_n_g": "Targets per game", "tgt_val": "EPA per target", "tgt_imp": "Receiving impact", "ypa": "Yards per pass",
          "ypc": "Yards per carry", "ypr": "Yards per catch", "int_rate": "Interception rate", "best_imp": "Best EPA impact",
          "prev_best_imp": "Last season's EPA impact", "prev_sh_main": "Last season's main share", "car_g": "Career games",
          "car_sacks": "Career sacks", "car_ints": "Career interceptions", "car_tds": "Career touchdowns",
          "sh_main": "Share of the team's main job", **{f"pos_{p}": f"Position: {p}" for p in GROUPS},
          "ped": "School's picks per draft (last 3)", "ped100": "School's top-100 picks per draft (last 3)", "ht_z": "Height for position",
          "wt_z": "Weight for position", "bmi_z": "Build for position", "main_g": "Main stat per game",
          "main_g_pct": "Main stat per game vs position", "sh_main_pct": "Main share vs position",
          "best_imp_pct": "EPA impact vs position", "prev_main_pct": "Last season's main stat vs position",
          "yrs_hs": "Years since high school"}
COMP_COLS = ["ht", "wt", "n_seasons", "team_net", "power", "sh_main", "best_imp", "sh_tgt", "sh_rush", "sh_rec_yds", "sh_tackles",
             "sh_sacks", "sh_pd", "db_val", "ypc", "ypr"]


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
    dm = DraftModel("mix").fit(draft_rows(T))
    sm = SuccessModel("mix").fit(success_rows(T))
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
            "ht": _ht(r.ht), "wt": r_(r.wt_listed, 0), "g": int(r.g if np.isfinite(r.g) else r.team_g),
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
