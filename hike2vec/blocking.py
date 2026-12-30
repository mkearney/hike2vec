"""How good each offensive lineman is, from who was on the field. NFL only. wpa.py turns it into wins.

Nobody publishes who blocked whom, and a line's five starters share nearly every snap, so one season can't tell them
apart. Several seasons can. Linemen get hurt, get benched, and change teams, and the plays with and without each one
say what he adds. ``ratings`` is a ridge regression of expected points added (EPA) on the linemen on the field, with
the team's season, the quarterback, and the defense's season held apart, so a good offense isn't mistaken for five
good linemen. Passes and runs are fit separately, and older seasons count less. It never looks ahead: a season's
ratings use that season and the ones before it.

On passes, each lineman starts from ``pressures`` instead of zero: whether the rushers he usually blocks got to the
quarterback more than they normally do.

Who was on the field for each play is known from 2016 through 2022. In other seasons, a lineman counts for his share of
the team's snaps in each game. Past seasons are in history/nfl/lineups.parquet and history/nfl/pressures.parquet, which
research/wpa/lineups.py builds. A season that isn't there yet is worked out from our own plays and the snap counts.
research/wpa.md has the tests.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve

from .config import HIST

LINEUPS, PRESSURES = HIST / "lineups.parquet", HIST / "pressures.parquet"
FIRST_PRESSURE = 2018           # the first season with pressures by defender
# Average plays at zero added to every lineman, on passes and on runs, and to quarterbacks and defenses. A
# lineman's sum came out worth just what it said the next season (slopes of 1.0).
RIDGE = {"pass": 2600.0, "run": 1400.0}
OTHER = 300.0
# Next to nothing for a team's season. With 300, a bad offense was partly blamed on whoever played for it the longest.
TEAM = 1.0
DECAY = 0.8                     # what a season counts next to the one after it
CLIP = 4.0                      # the most one play can count, in EPA
OUR_EPA = 1.18                  # our EPA is this much more spread out than the lineup file's
# Who a pass rusher usually beats: each lineman's weight by where he plays (tackle, guard, or center)
BEATEN = {"edge": {"T": 0.40, "G": 0.067, "C": 0.067}, "inside": {"T": 0.08, "G": 0.28, "C": 0.28}}
RUSHER_PAD = 150                # average dropbacks added to a rusher's own pressure rate
PRESSURE_PAD = 500              # and to a lineman's
PRESSURE = 1.0                  # what a pressure costs, in EPA


def rows(P: pd.DataFrame, snaps: pd.DataFrame) -> pd.DataFrame:
    """One season's runs and passes by game, offense, and quarterback, from our own plays: event_id, season, off, def,
    kind, qb, n, e (EPA), and the linemen and how much each was on the field (``line`` and ``share``, joined by ";")."""
    flag = lambda c: P[c].fillna(False).astype(bool)      # noqa: E731
    p = P[P["kind"].isin(["pass", "rush"]) & P["down"].between(1, 4) & ~flag("no_play") & ~flag("kneel") & ~flag("spike")]
    p = pd.DataFrame({"event_id": p["event_id"].astype(str), "season": p["season"].astype(int), "off": p["off"].astype(str),
                      "def": p["def"].astype(str), "kind": p["kind"].map({"pass": "pass", "rush": "run"}),
                      "qb": p["passer_id"].astype(object).where(p["kind"] == "pass"), "e": p["epa"].clip(-CLIP, CLIP).fillna(0) / OUR_EPA})
    main = p.dropna(subset=["qb"]).groupby(["event_id", "off"])["qb"].agg(lambda v: v.mode().iloc[0])
    p["qb"] = p["qb"].where(p["qb"].notna(), main.reindex(pd.MultiIndex.from_frame(p[["event_id", "off"]])).to_numpy()).fillna("")
    out = p.groupby(["event_id", "season", "off", "def", "kind", "qb"]).agg(n=("e", "size"), e=("e", "sum")).reset_index()
    ol = snaps[(snaps["grp"] == "OL") & (snaps["off"] > 0)]
    L = ol.assign(share=ol["off"].clip(upper=1).round(3).astype(str)).groupby(["event_id", "team_id"]).agg(line=("athlete_id", ";".join), share=("share", ";".join))
    return out.join(L, on=["event_id", "off"]).fillna({"line": "", "share": ""})


def pressures(season: int, games: pd.DataFrame, snaps: pd.DataFrame, plays: pd.DataFrame) -> pd.DataFrame:
    """One season's pressures by lineman: season, athlete_id, db (dropbacks he was out there for), and beat (pressures
    he was likely beaten for, above what those rushers usually get and above his linemates and others at his spot).
    ``plays`` are that season's ``rows``."""
    from .roster import _file
    from .config import current_season
    cols = ["season", "athlete_id", "db", "beat"]
    if season < FIRST_PRESSURE:
        return pd.DataFrame(columns=cols)
    a = pd.read_parquet(_file("pfr_advstats", f"advstats_week_def_{season}.parquet", season >= current_season()),
                        columns=["game_id", "pfr_player_id", "def_pressures"])
    sched = pd.read_csv(_file("schedules", "games.csv", fresh=True), usecols=["game_id", "espn"]).dropna()
    a["event_id"] = a["game_id"].map(dict(zip(sched["game_id"], sched["espn"].astype("int64").astype(str))))
    ids = pd.read_parquet(_file("players", "players.parquet", fresh=True), columns=["pfr_id", "espn_id"]).dropna().drop_duplicates("pfr_id")
    a["athlete_id"] = a["pfr_player_id"].map(dict(zip(ids["pfr_id"], pd.to_numeric(ids["espn_id"]).astype("int64").astype(str))))
    a = a.dropna().groupby(["event_id", "athlete_id"])["def_pressures"].sum()
    return beaten(a, snaps, plays).assign(season=season)[cols]


def beaten(got: pd.Series, snaps: pd.DataFrame, plays: pd.DataFrame) -> pd.DataFrame:
    """``pressures`` for one season, from each defender's pressures by game (``got``, by event_id and athlete_id)."""
    db = plays[plays["kind"] == "pass"].groupby(["event_id", "off", "def"])["n"].sum().reset_index()
    db = db[db["event_id"].isin(got.index.get_level_values(0))]          # games whose charting is out
    D = snaps.loc[snaps["spot"].isin(list(BEATEN)) & (snaps["def"] > 0), ["event_id", "team_id", "athlete_id", "spot", "def"]].rename(columns={"def": "sn"})
    D = D.merge(db, left_on=["event_id", "team_id"], right_on=["event_id", "def"])
    D["p"] = got.reindex(pd.MultiIndex.from_frame(D[["event_id", "athlete_id"]])).fillna(0).to_numpy()
    D["n"] = D["n"] * D["sn"]
    # what this rusher gets in his other games
    s, t = D.groupby("spot")[["p", "n"]].transform("sum"), D.groupby("athlete_id")[["p", "n"]].transform("sum")
    usual = (t["p"] - D["p"] + RUSHER_PAD * s["p"] / s["n"]) / (t["n"] - D["n"] + RUSHER_PAD)
    over = (D["p"] - usual * D["n"]).groupby([D["event_id"], D["off"], D["spot"]]).sum()
    L = snaps.loc[(snaps["grp"] == "OL") & (snaps["off"] > 0), ["event_id", "team_id", "athlete_id", "spot", "off"]].reset_index(drop=True)
    at = pd.MultiIndex.from_frame(L[["event_id", "team_id"]])
    L["db"] = db.set_index(["event_id", "off"])["n"].reindex(at).fillna(0).to_numpy() * L["off"]
    L["beat"] = 0.0
    for spot, weight in BEATEN.items():
        w = L["spot"].map(weight).fillna(weight["G"]) * L["off"]
        got_by = over[over.index.get_level_values(2) == spot].droplevel(2).reindex(at).fillna(0).to_numpy()
        L["beat"] += got_by * w / w.groupby([L["event_id"], L["team_id"]]).transform("sum")
    g = L[L["db"] > 0].groupby(["team_id", "athlete_id"]).agg(beat=("beat", "sum"), db=("db", "sum"), spot=("spot", lambda v: v.mode().iloc[0])).reset_index()
    for by in ("spot", "team_id"):
        m = g.groupby(by)[["beat", "db"]].transform("sum")
        g["beat"] -= m["beat"] / m["db"] * g["db"]
    return g.groupby("athlete_id")[["beat", "db"]].sum().reset_index()


def prior(B: pd.DataFrame, season: int) -> pd.Series:
    """Where each lineman starts on passes, in EPA a play, from his ``pressures`` through ``season``."""
    b = B[B["season"] <= season]
    w = DECAY ** (season - b["season"].astype(int))
    g = pd.DataFrame({"a": b["athlete_id"], "beat": b["beat"].astype(float) * w, "db": b["db"].astype(float) * w}).groupby("a").sum()
    return -PRESSURE * g["beat"] / (g["db"] + PRESSURE_PAD)


def _fit(R: pd.DataFrame, season: int, ridge: float, start: pd.Series) -> pd.Series:
    """Ridge regression of EPA a play on who was on the line, pulled toward ``start``."""
    R = R.reset_index(drop=True)
    who = R[["line", "share"]].apply(lambda c: c.str.split(";")).explode(["line", "share"])
    who = who[who["line"].fillna("") != ""]
    line, names = pd.factorize(who["line"])
    parts = [sp.csr_matrix((who["share"].astype(float), (who.index, line)), shape=(len(R), len(names)))]
    yr = R["season"].astype(str)
    pen = [np.full(len(names), ridge)]
    for key, pull in ((R["off"] + yr, TEAM), (R["def"] + yr, OTHER), (R["qb"], OTHER)):
        k, u = pd.factorize(key)
        pen.append(np.full(len(u), pull))
        parts.append(sp.csr_matrix((np.ones(len(R)), (np.arange(len(R)), k)), shape=(len(R), len(u))))
    X = sp.hstack(parts).tocsr()
    b0 = np.zeros(X.shape[1])
    b0[:len(names)] = start.reindex(names).fillna(0)
    avg = R.groupby("season")[["e", "n"]].transform("sum")
    n = R["n"].to_numpy() * DECAY ** (season - R["season"].to_numpy())
    y = (R["e"] / R["n"] - avg["e"] / avg["n"]).to_numpy() - X @ b0
    b = b0 + spsolve((X.T @ sp.diags(n) @ X + sp.diags(np.concatenate(pen))).tocsc(), X.T @ (n * y))
    return pd.Series(b[:len(names)], index=names)


def ratings(R: pd.DataFrame, B: pd.DataFrame, season: int) -> pd.DataFrame:
    """Every lineman's rating through ``season``: ``pass`` and ``run``, in EPA a play above average, by athlete_id."""
    R = R[R["season"] <= season]
    start = {"pass": prior(B, season), "run": pd.Series(dtype=float)}
    return pd.DataFrame({k: _fit(R[R["kind"] == k], season, RIDGE[k], start[k]) for k in RIDGE}).fillna(0.0)
