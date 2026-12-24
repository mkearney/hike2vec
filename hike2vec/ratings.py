"""Team ratings, all point-in-time (each game sees only games played before its week):

* Adjusted points and EPA: weighted ridge regressions of each team-game's points scored (and EPA per play,
  pass and run EPA, success rate) on the team's offense, the opponent's defense and home field. Solved once per
  week from that season's games so far, and once at the end of each season (the prior for the next one).
* Elo: the classic football version (K = 20, margin-of-victory multiplier, a third of the way back to average
  between seasons), on the points scale (25 Elo points = 1 point). College also gets one that starts over every season
  (``season_elo``).
* Dynamic (Kalman) ratings: one number per team that drifts a little each week and a lot between seasons, updated by
  every game (``track``). There are four: the margin's, the play grade's (grades.py), and two for the totals model,
  how many points and how many plays a team's games run above average.

College football spreads much wider than the NFL, so its Elo and Kalman settings differ, and each team starts from
and regresses toward the average of its level (FCS teams start about 25 points below an average FBS team). The
adjusted ratings do the same: an FCS offense and defense each get a shared level term, and the ridge pulls an FCS
team toward the FCS average instead of the FBS one.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import COLLEGE, regular_weeks
from .epa import offense_plays
from .grades import MIN_PLAYS

POST_WK = {"Wild Card": 1, "Divisional": 2, "Conference": 3, "Super Bowl": 4}
STATS = ["pts", "epa", "pass", "rush", "sr"]


def _college_post(dates: pd.Series) -> np.ndarray:
    """College postseason weeks by date: bowls before Christmas and the CFP first round 1, around New Year 2,
    the semifinals 3, the title game 4."""
    d = pd.to_datetime(dates, utc=True, errors="coerce")
    md = d.dt.month * 100 + d.dt.day
    return np.select([(md >= 1200) & (md < 1224), md >= 1224, md < 106, md < 115], [1, 2, 2, 3], 4)


def week_index(games: pd.DataFrame) -> pd.Series:
    rw = games["season"].map(regular_weeks)
    if COLLEGE:
        post = pd.Series(_college_post(games["date"]), index=games.index)
    else:
        post = games["round"].map(POST_WK).fillna(0)
    return np.where(games["stype"] == 3, rw + post, games["week"]).astype(int)


def team_games(games: pd.DataFrame, plays: pd.DataFrame, fcs: set[tuple[int, str]] | None = None) -> pd.DataFrame:
    """One row per team per finished game: points for and against, and the offense's EPA by play type. An offense with
    too few listed plays has no EPA: some older college games list little but the scoring plays, worth 2 to 4 points
    each. ``fcs``: college (season, team) pairs below FBS, flagged so the adjusted ratings give them their own average."""
    g = games[games["home_pts"].notna()].copy()
    g["wk"] = week_index(g)
    o = offense_plays(plays)
    agg = o.groupby(["event_id", "off"]).agg(
        n=("epa", "size"), epa=("epa", "mean"), sr=("success", "mean"),
        n_pass=("kind", lambda k: (k == "pass").sum()))
    ps = o[o["kind"] == "pass"].groupby(["event_id", "off"])["epa"].mean().rename("pass")
    rs = o[o["kind"] == "rush"].groupby(["event_id", "off"])["epa"].mean().rename("rush")
    agg = agg[agg["n"] > MIN_PLAYS].join(ps).join(rs).reset_index().rename(columns={"off": "team"})
    rows = []
    for side, opp, sgn in (("home", "away", 1), ("away", "home", -1)):
        x = pd.DataFrame({"event_id": g["event_id"], "season": g["season"], "wk": g["wk"], "stype": g["stype"],
                          "date": g["date"], "team": g[f"{side}_id"], "opp": g[f"{opp}_id"],
                          "home": np.where(g["neutral"], 0, sgn), "pts": g[f"{side}_pts"], "opp_pts": g[f"{opp}_pts"]})
        rows.append(x)
    tg = pd.concat(rows, ignore_index=True)
    tg = tg.merge(agg, on=["event_id", "team"], how="left")
    if fcs:
        tg["fcs"] = [(s, t) in fcs for s, t in zip(tg["season"], tg["team"])]
        tg["opp_fcs"] = [(s, t) in fcs for s, t in zip(tg["season"], tg["opp"])]
    return tg.sort_values(["date", "event_id", "team"]).reset_index(drop=True)


def _ridge(tg: pd.DataFrame, teams: list[str], col: str, wcol: str | None, lam: float,
           low: set[str] | None = None) -> tuple[dict, dict, float, float]:
    """value ~ mu + off[team] + def[opp] + hfa*home, ridge on off/def. Returns off, def (allowed, + = worse), hfa, mu.
    With FCS flags (college), two unpenalized level terms move FCS offenses and defenses as a group, so the ridge
    shrinks each FCS team toward the FCS average. Their returned ratings include the level term. In the margin
    backtest (ratings before each week predicting FBS games, 2015-2026) this cut the typical miss from 17.18 to 16.99
    points, mostly in weeks 3 to 6 (research/college_epa.md). ``low`` lists every FCS team, so one with no plays or no
    games yet is rated an average FCS team and not an average FBS one."""
    d = tg[tg[col].notna()]
    if not len(d):
        return {t: 0.0 for t in teams}, {t: 0.0 for t in teams}, 0.0, 0.0
    idx = {t: i for i, t in enumerate(teams)}
    n, T = len(d), len(teams)
    lv = "fcs" in d and bool(d["fcs"].any() or d["opp_fcs"].any())
    k = 2 * T + 2
    X = np.zeros((n, k + 2 * lv))
    r = np.arange(n)
    X[r, d["team"].map(idx).to_numpy()] = 1
    X[r, T + d["opp"].map(idx).to_numpy()] = 1
    X[:, 2 * T] = d["home"].to_numpy(float)
    X[:, 2 * T + 1] = 1
    if lv:
        X[:, k] = d["fcs"].to_numpy(float)
        X[:, k + 1] = d["opp_fcs"].to_numpy(float)
    y = d[col].to_numpy(float)
    w = d[wcol].to_numpy(float) if wcol else np.ones(n)
    w = np.nan_to_num(w)
    A = X.T @ (X * w[:, None])
    pen = np.full(X.shape[1], lam * (np.median(w) if wcol else 1.0))
    pen[2 * T:] = 1e-6
    A[np.diag_indices_from(A)] += pen
    b = X.T @ (w * y)
    beta = np.linalg.solve(A, b)
    off = {t: float(beta[i]) for t, i in idx.items()}
    de = {t: float(beta[T + i]) for t, i in idx.items()}
    if lv:
        for t in (fcs_teams(d) if low is None else low) & set(idx):
            off[t] += float(beta[k])
            de[t] += float(beta[k + 1])
    return off, de, float(beta[2 * T]), float(beta[2 * T + 1])


def fcs_teams(tg: pd.DataFrame) -> set[str]:
    """College: every team below FBS in a set of team-games (none in the NFL)."""
    return set(tg.loc[tg["fcs"], "team"]) | set(tg.loc[tg["opp_fcs"], "opp"]) if "fcs" in tg else set()


LAMBDA = {"pts": 2.5, "epa": 2.5, "pass": 3.0, "rush": 3.0, "sr": 2.5}
# NFL: a game's weight in the adjusted ratings halves every HALF_LIFE weeks, so a team's ratings follow its form.
# Four weeks was best in the backtest (16 and 8 helped less). College isn't tuned for it yet.
HALF_LIFE = None if COLLEGE else 4.0
WEIGHT = {"pts": None, "epa": "n", "pass": "n", "rush": "n", "sr": "n"}


def decay(wk, now) -> np.ndarray | None:
    """Recency weights for games played in weeks ``wk`` as of week ``now`` (None: equal weights)."""
    if HALF_LIFE is None:
        return None
    return 0.5 ** ((now - np.asarray(wk, float)) / HALF_LIFE)


def solve(tg: pd.DataFrame, teams: list[str], dw=None, low: set[str] | None = None) -> pd.DataFrame:
    """Adjusted offense and defense for every stat from one set of team-games (``dw``: optional recency weights,
    ``low``: college, every FCS team in ``teams``)."""
    out = pd.DataFrame({"team": teams})
    if dw is not None:
        tg = tg.assign(_dw=np.asarray(dw, float))
    for s in STATS:
        if dw is None:
            off, de, hfa, mu = _ridge(tg, teams, s, WEIGHT[s], LAMBDA[s], low)
        else:
            tg = tg.assign(_w=tg["_dw"] * (tg[WEIGHT[s]].fillna(0) if WEIGHT[s] else 1.0))
            off, de, hfa, mu = _ridge(tg, teams, s, "_w", LAMBDA[s], low)
        out[f"{s}_o"] = out["team"].map(off)
        out[f"{s}_d"] = out["team"].map(de)
        if s == "pts":
            out.attrs["hfa"] = hfa
            out.attrs["mu"] = mu
    gp = tg.groupby("team").size()
    out["gp"] = out["team"].map(gp).fillna(0).astype(int)
    return out


def snapshots(tg: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Point-in-time adjusted ratings before every week of every season (current season only), and each season's
    final ratings (the prior for the next season)."""
    snaps, finals = [], []
    for s, d in tg.groupby("season"):
        teams, low = sorted(set(d["team"]) | set(d["opp"])), fcs_teams(d)
        for wk in sorted(d["wk"].unique()):
            past = d[d["wk"] < wk]
            r = solve(past, teams, decay(past["wk"], wk), low) if len(past) else pd.DataFrame({"team": teams, **{f"{x}_{k}": 0.0 for x in STATS for k in "od"}, "gp": 0})
            r["season"], r["wk"] = s, wk
            snaps.append(r)
        f = solve(d, teams, decay(d["wk"], d["wk"].max() + 1), low)
        f["season"] = s
        f.attrs.clear()
        finals.append(f)
    return pd.concat(snaps, ignore_index=True), pd.concat(finals, ignore_index=True)


def fill_finals(finals: pd.DataFrame, members: dict[int, dict[str, dict]]) -> pd.DataFrame:
    """College: a team that didn't play last season (new to Division I, or sitting out 2020) gets its level's average
    as its last-season rating. Left empty it would read as 0, an average FBS team. ``members``: season -> team -> level."""
    cols = [f"{x}_{k}" for x in STATS for k in "od"]
    rows = []
    for s, f in finals.groupby("season"):
        level = f["team"].map({t: m["level"] for t, m in (members.get(s) or {}).items()})
        mean = f[cols].groupby(level).mean()
        for t, m in (members.get(s + 1) or {}).items():
            if t not in set(f["team"]) and m["level"] in mean.index:
                rows.append({"season": s, "team": t, "gp": 0, **mean.loc[m["level"]]})
    return pd.concat([finals, pd.DataFrame(rows)], ignore_index=True) if rows else finals


# ------------------------------------------------------------------ Elo
ELO_K, ELO_HFA, ELO_REVERT = (25.0, 62.0, 0.3) if COLLEGE else (20.0, 48.0, 1 / 3)
# College's game model takes a second Elo in place of the ordinary one. It starts over every season and moves faster, so it
# says how this season is going, and the margin rating remembers the years before. The ordinary one said nearly the same
# thing as the margin rating, and it adds nothing on top of these two (research/college_settings.md).
SEASON_ELO = {"k": 45.0, "revert": 1.0}


def level(prior: dict | None, t: str, season: int | None = None) -> float:
    """A team's level average in points that season (college: 0 for FBS, negative for FCS). ``prior`` maps a team to
    a number, or to {season: number} for teams whose level changed. A season it lacks takes the latest one before
    it, else the earliest one. Using a team's current level for every season would start a team that moved up from
    FCS as an FBS team years before it got there, which the backtest has no way of knowing."""
    v = (prior or {}).get(t, 0.0)
    if not isinstance(v, dict):
        return float(v)
    if not v:
        return 0.0
    if season in v:
        return float(v[season])
    before = [s for s in v if season is not None and s <= season]
    return float(v[max(before)] if before else v[min(v)])


def _base(prior: dict | None, t: str, season: int | None = None) -> float:
    """A team's level average in Elo points (1505 = an average FBS or NFL team)."""
    return 1505.0 + 25.0 * level(prior, t, season)


def elo(games: pd.DataFrame, prior: dict | None = None, k: float | None = None,
        revert: float | None = None) -> tuple[pd.DataFrame, dict]:
    """Pre-game Elo for both teams of every finished game, and the current ratings. ``prior``: team -> its level's
    average in points (college: 0 for FBS, negative for FCS), or team -> {season: that}; see ``level``. ``k`` and
    ``revert`` are ELO_K and ELO_REVERT unless given."""
    k, revert = ELO_K if k is None else k, ELO_REVERT if revert is None else revert
    g = games[games["home_pts"].notna()].sort_values("date")
    R: dict[str, float] = {}
    last_season = None
    pre = []
    for r in g.itertuples():
        if r.season != last_season:
            for t in R:
                R[t] = _base(prior, t, r.season) + (R[t] - _base(prior, t, r.season)) * (1 - revert)
            last_season = r.season
        h = R.get(r.home_id, _base(prior, r.home_id, r.season))
        a = R.get(r.away_id, _base(prior, r.away_id, r.season))
        pre.append((r.event_id, h, a))
        hfa = 0 if r.neutral else ELO_HFA
        diff = h + hfa - a
        exp = 1 / (1 + 10 ** (-diff / 400))
        mov = r.home_pts - r.away_pts
        res = 1.0 if mov > 0 else 0.0 if mov < 0 else 0.5
        mult = np.log(abs(mov) + 1) * 2.2 / ((diff if mov > 0 else -diff) * 0.001 + 2.2)
        move = k * mult * (res - exp)
        R[r.home_id] = h + move
        R[r.away_id] = a - move
    return pd.DataFrame(pre, columns=["event_id", "elo_h", "elo_a"]), R


def elo_now(R: dict, season_rolled: bool, prior: dict | None = None, season: int | None = None) -> dict:
    return {t: (_base(prior, t, season) + (v - _base(prior, t, season)) * (1 - ELO_REVERT)) if season_rolled else v
            for t, v in R.items()}


def season_elo(games: pd.DataFrame, prior: dict | None = None) -> tuple[pd.DataFrame, dict]:
    """SEASON_ELO, in points above an average FBS team: each game's ratings before it (h, a), and every team's now, with
    the season they're from. Before a team's first game of a season, its rating is its level's average."""
    pre, R = elo(games, prior, **SEASON_ELO)
    out = pd.DataFrame({"event_id": pre["event_id"], "h": (pre["elo_h"] - 1505.0) / 25.0, "a": (pre["elo_a"] - 1505.0) / 25.0})
    done = games.loc[games["home_pts"].notna(), "season"]
    return out, {"season": done.max() if len(done) else None, "now": {t: (v - 1505.0) / 25.0 for t, v in R.items()}}


# ------------------------------------------------------------------ Kalman
# obs_sd: how far one game lands from the ratings. week_sd: drift per week. carry and season_sd: how much of a rating
# lasts into the next season, and the new doubt. init_sd: doubt about a team's first game.
# College's come from a search that saw only earlier seasons (research/college_settings.md). Everything carries over, since
# good college teams stay good. And home field stays in the margins: the teams that host more games than they travel to are
# a little better than their results say, about 0.3 points for each extra home game, and this picks that up.
KAL = ({"obs_sd": 15.5, "week_sd": 0.6, "carry": 1.0, "season_sd": 6.0, "hfa": 0.0, "init_sd": 17.0} if COLLEGE else
       {"obs_sd": 13.0, "week_sd": 0.9, "carry": 0.65, "season_sd": 3.0, "hfa": 2.0, "init_sd": 5.0})
# How a team plays lasts longer than its results do, so more of the play grade carries over between seasons
PLAY = ({"obs_sd": 10.0, "week_sd": 1.5, "carry": 0.95, "season_sd": 7.0, "init_sd": 10.0} if COLLEGE else
        {"obs_sd": 10.0, "week_sd": 1.0, "carry": 0.8, "season_sd": 3.0, "init_sd": 5.0})
# Totals: a game's points and its plays, against last season's average
SCORING = ({"obs_sd": 16.0, "week_sd": 1.2, "carry": 0.7, "season_sd": 6.0, "init_sd": 9.0} if COLLEGE else
           {"obs_sd": 13.0, "week_sd": 0.9, "carry": 0.65, "season_sd": 3.5, "init_sd": 5.0})
PACE = ({"obs_sd": 12.8, "week_sd": 1.0, "carry": 0.7, "season_sd": 4.8, "init_sd": 7.2} if COLLEGE else
        {"obs_sd": 8.7, "week_sd": 0.6, "carry": 0.65, "season_sd": 2.3, "init_sd": 3.3})


def track(games: pd.DataFrame, y, P: dict, prior: dict | None = None, sign: int = -1) -> tuple[pd.DataFrame, dict]:
    """One rating per team from one number per game (``y``, aligned with ``games``; missing values are skipped).
    ``sign`` -1 rates a difference, home minus away, such as the margin. +1 rates a sum, such as the total. ``prior``
    holds each team's level (see ``level``), which its rating starts from and regresses toward.

    The filter keeps the covariance between every pair of teams, so a result also moves the teams' past opponents: when
    a team you beat in September turns out to be good, your rating goes up. A day's games are all rated from the
    results through the day before.

    Returns each game's ratings before it (h, a, and their sds) and the state after the last game (see ``latest``)."""
    from scipy.linalg.blas import dger
    done = games["home_pts"].notna().to_numpy()
    g = games[done].assign(_y=np.asarray(y, float)[done]).sort_values("date")
    teams = sorted(set(g["home_id"]) | set(g["away_id"]))
    ix = {t: i for i, t in enumerate(teams)}
    h, a = g["home_id"].map(ix).to_numpy(), g["away_id"].map(ix).to_numpy()
    season, wk, obs = g["season"].to_numpy(), week_index(g), g["_y"].to_numpy()
    day = pd.to_datetime(g["date"], utc=True).dt.tz_convert("America/New_York").dt.date.to_numpy()
    n = len(teams)
    M, C, known, diag = np.zeros(n), np.zeros((n, n), order="F"), np.zeros(n, bool), np.diag_indices(n)
    pre = np.zeros((len(g), 4))
    s, w, i = None, 0, 0
    while i < len(g):
        j = i
        while j < len(g) and day[j] == day[i]:
            j += 1
        if season[i] != s:           # a new season: part of the way back to the team's level, with more doubt
            s, w = season[i], wk[i]
            mu = np.array([level(prior, t, s) for t in teams])
            M = np.where(known, mu + (M - mu) * P["carry"], mu)
            C *= P["carry"] ** 2
            C[diag] += np.where(known, P["season_sd"] ** 2, 0.0)
        elif wk[i] > w:
            C[diag] += np.where(known, P["week_sd"] ** 2 * (wk[i] - w), 0.0)
            w = wk[i]
        for t in {*h[i:j], *a[i:j]}:
            if not known[t]:
                known[t], C[t, t] = True, P["init_sd"] ** 2
        sd = np.sqrt(C[diag])
        pre[i:j] = np.column_stack([M[h[i:j]], M[a[i:j]], sd[h[i:j]], sd[a[i:j]]])
        for k in range(i, j):
            if np.isnan(obs[k]):
                continue
            c = C[:, h[k]] + sign * C[:, a[k]]
            s2 = c[h[k]] + sign * c[a[k]] + P["obs_sd"] ** 2
            M += c * ((obs[k] - M[h[k]] - sign * M[a[k]]) / s2)
            C = dger(-1.0 / s2, c, c, a=C, overwrite_a=1)      # C -= outer(c, c) / s2, in place
        i = j
    out = pd.DataFrame(pre, columns=["h", "a", "sd_h", "sd_a"])
    out.insert(0, "event_id", g["event_id"].to_numpy())
    return out, {"M": {t: float(M[i]) for t, i in ix.items()}, "V": {t: float(C[i, i]) for t, i in ix.items()},
                 "last": (s, w), "prior": dict(prior or {}), "P": P}


def latest(S: dict, t: str, season: int, wk: int) -> tuple[float, float]:
    """A team's rating and its sd going into week ``wk`` of ``season``, from the state ``track`` returns."""
    P, mu = S["P"], level(S["prior"], t, season)
    if t not in S["M"]:
        return mu, P["init_sd"]
    m, v = S["M"][t], S["V"][t]
    if S["last"][0] != season:
        return mu + (m - mu) * P["carry"], float(np.sqrt(v * P["carry"] ** 2 + P["season_sd"] ** 2))
    return m, float(np.sqrt(v + P["week_sd"] ** 2 * max(0, wk - S["last"][1])))


def kalman(games: pd.DataFrame, P: dict = KAL, prior: dict | None = None) -> tuple[pd.DataFrame, dict]:
    """The margin's rating, with home field taken out."""
    y = games["home_pts"] - games["away_pts"] - np.where(games["neutral"].fillna(False).astype(bool), 0.0, P["hfa"])
    pre, S = track(games, y, P, prior)
    return pre.rename(columns={"h": "kal_h", "a": "kal_a", "sd_h": "kal_sd_h", "sd_a": "kal_sd_a"}), S


def from_plays(games: pd.DataFrame, grades: pd.DataFrame, prior: dict | None = None) -> dict[str, tuple[pd.DataFrame, dict]]:
    """The other three ratings, by name: ``play`` (the play grade), and ``scoring`` and ``pace`` (the points and plays
    in a team's games, above last season's average). ``grades``: grades.game_grades."""
    g = games.merge(grades, on="event_id", how="left")

    def above(x):
        m = x.groupby(g["season"]).mean()
        return x - g["season"].map(lambda s: m.get(s - 1, m.get(s, np.nan)))
    return {"play": track(g, g["play"], PLAY, prior),
            "scoring": track(g, above((g["home_pts"] + g["away_pts"]).astype(float)), SCORING, sign=1),
            "pace": track(g, above(g["plays"]), PACE, sign=1)}
