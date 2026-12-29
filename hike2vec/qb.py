"""Quarterbacks: who started each game, how good each passer was before it, and who starts the next one.

A quarterback's value is EPA per play above the league's average at the time, shrunk toward a below-average prior (most
quarterbacks without a track record are backups or rookies). It blends two measures, half each:

* EPA on the quarterback's dropbacks (passes, sacks and scrambles) and designed runs, each measured against the league's
  average play of its kind. College text doesn't flag scrambles, so there every quarterback run counts as a run.
* ESPN's Total QBR from the box score, weighted by the plays it covers and put on the EPA scale (about 76 QBR points
  per 1.0 EPA per play, fit from player-seasons). QBR credits the passer with what charting sees and play-by-play
  doesn't: drops, throwaways, pressure, yards after the catch. ESPN has college QBR for FBS games only.

Past seasons count less: last season at 60 percent, the one before at 36 percent. A finished game's starter is the
quarterback who took the team's first dropback (``starters``); before a game that hasn't happened, the starter comes
from the quarterback the team finished its last game with and the injury report. A starter listed Questionable doesn't always play, so the next game is priced with both quarterbacks, weighted
by how often such starters have played (``p_questionable``).

The game models get ``qb_delta``: the starter's value minus the average value of the team's recent starters, in
EPA per play. A team's ratings are built from games its usual quarterback played, so the delta is what
changes when someone else takes the snaps. College's linear model also gets ``qb_new``, how unproven the starter is
(``unproven``).
"""
from __future__ import annotations

import re
from collections import defaultdict

import numpy as np
import pandas as pd

from .epa import offense_plays

DECAY = 0.6
from .config import COLLEGE, ROOT

K_SHRINK = 250.0       # plays of prior weight
# EPA per play vs league average for a quarterback without a track record. NFL: set by where the quarterback was drafted
# (ESPN's draft records on the college side, 2009 on): first round -0.10, rounds two and three -0.20, anyone else
# (later picks, undrafted, unknown) -0.30. Backups really are that much worse, and in the backtest these priors beat
# the old flat -0.08 by 0.004 log loss. College: the flat -0.08.
PRIOR = -0.08 if COLLEGE else -0.30
DRAFT_PRIOR = ((32, -0.10), (100, -0.20))
# Share of the value that comes from Total QBR (the rest from EPA), and QBR points per 1.0 EPA per play (fit once, on
# player-seasons with 200 or more plays of each). In the NFL backtest the half-and-half blend beat EPA alone by 0.0005 log loss,
# most of it in games where a team changed quarterbacks. ESPN has college QBR for FBS games only, so an FCS
# quarterback's value is EPA alone. Designed runs count toward the EPA half (RUNS): worth 0.0003 in the NFL and
# 0.0016 in college, better in all 14 college seasons.
W_QBR = 0.5
RUNS = True
QBR_SCALE = 75.0
# How often a quarterback listed Questionable on the final injury report started, 2016-2025 (nflverse's injury
# reports matched to ESPN's starts): 61 percent of starters who started the team's previous game (158 cases) and 41
# percent of regulars coming back from a missed game (69 cases). Starters listed Doubtful never started (0 of 47), so
# Doubtful counts as out. ESPN keeps no injury history, so these are fixed numbers.
P_START_QUESTIONABLE = 0.61
P_RETURN_QUESTIONABLE = 0.41
# The same by the last practice report before the game, 2016 to December 2026: (starters, regulars coming back). Starters
# started 32 of 35 after a full practice, 70 of 129 after a limited one, and 10 of 21 without one. Regulars coming back
# started 11 of 15, 15 of 51, and 0 of 3. Each is pulled toward the overall rate above with eight cases of weight.
P_PRACTICE = {"full": (0.86, 0.62), "limited": (0.55, 0.31), "none": (0.51, 0.30)}
# A quarterback has at least this many dropbacks, and at least this many a game in the games with one. A running back or
# receiver who throws the odd trick pass averages about one.
MIN_QB_DROPBACKS, MIN_QB_PER_GAME = 10, 2.0


def p_questionable(returning: bool, practice: str | None = None) -> float:
    """The chance a quarterback listed Questionable starts, by how much he practiced (a key of P_PRACTICE) when known."""
    if practice in P_PRACTICE:
        return P_PRACTICE[practice][int(returning)]
    return P_RETURN_QUESTIONABLE if returning else P_START_QUESTIONABLE


def quarterbacks(d: pd.DataFrame) -> set:
    """The passers who count as quarterbacks, from one row per dropback (passer_id, event_id) or one row per passer and
    game with the number of dropbacks in ``db``."""
    k = ["passer_id", "event_id"]
    g = (d.groupby(k)["db"].sum() if "db" in d else d.groupby(k).size()).groupby("passer_id").agg(["sum", "mean"])
    return set(g[(g["sum"] >= MIN_QB_DROPBACKS) & (g["mean"] >= MIN_QB_PER_GAME)].index)


def draft_priors() -> dict[str, float]:
    """NFL athlete id -> prior, from the drafts and college bios committed under history/cfb/."""
    if COLLEGE:
        return {}
    import glob
    files = glob.glob(str(ROOT / "history" / "cfb" / "draft" / "*.parquet"))
    if not files:
        return {}
    d = pd.concat([pd.read_parquet(f) for f in files])
    d = d[d["overall"].notna()]
    bios = ROOT / "history" / "cfb" / "bios.parquet"
    pro = {}
    if bios.exists():
        b = pd.read_parquet(bios)
        if "pro_id" in b:
            pro = b.dropna(subset=["pro_id"]).set_index("athlete_id")["pro_id"].to_dict()
    nid = d["nfl_id"].fillna(d["athlete_id"].map(pro)).fillna(d["athlete_id"]) if "nfl_id" in d else d["athlete_id"]
    out = {}
    for i, pk in zip(nid, d["overall"]):
        out[str(i)] = next((v for k, v in DRAFT_PRIOR if pk <= k), PRIOR)
    return out
# the recent-starter baseline: the team's last 12 starts, each one before weighing 0.85 as much (8 and 0.8 before
# December 2026; the longer memory was a little better in the backtest, in both leagues). In college all 12 count the same.
BASELINE_GAMES = 12
BASE_DECAY = 1.0 if COLLEGE else 0.85
# Plays until a quarterback counts as half proven (``unproven``). College teams with a new quarterback did about 2.5 points
# worse than their ratings and the quarterback's value said (research/college_settings.md). A much lower PRIOR would say the
# same thing, but then a freshman's value would be a number nobody plays like. In the NFL, draft position covers this.
UNPROVEN = 120.0


def unproven(n: float) -> float:
    """1 for a quarterback who has never played, a half after UNPROVEN plays, and toward 0 from there. ``n``: the
    quarterback's plays so far, with past seasons counting less (QBBook.value)."""
    return UNPROVEN / (n + UNPROVEN)


LEAGUE_N = 2000        # each season's running league average starts from this many plays at last season's average


def _day(date: pd.Series) -> pd.Series:
    """The calendar day of each kickoff, in Eastern time."""
    return pd.to_datetime(date, utc=True, format="ISO8601").dt.tz_convert("America/New_York").dt.date


def league_average(v: pd.Series, n: pd.Series, games: pd.DataFrame) -> pd.Series:
    """The league's average per play as of every game (by event id): the season's plays through that day, on top of
    LEAGUE_N at last season's average. The whole season's average would tell a September game how the rest of the
    year went. ``v`` and ``n`` hold each game's total and its plays, by event id."""
    g = games[["event_id", "season", "date"]].drop_duplicates("event_id").set_index("event_id")
    t = pd.DataFrame({"season": g["season"], "day": _day(g["date"]), "v": v, "n": n}).reindex(g.index)
    t = t.fillna({"v": 0.0, "n": 0.0})
    s = t.groupby(["season", "day"])[["v", "n"]].sum()
    so_far, year = s.groupby(level=0).cumsum(), s.groupby(level=0).sum()
    last = pd.Series(so_far.index.get_level_values(0) - 1, index=so_far.index).map(year["v"] / year["n"].where(year["n"] > 0))
    k = last.notna() * LEAGUE_N
    avg = (so_far["v"] + k * last.fillna(0.0)) / (so_far["n"] + k)
    return pd.Series(avg.reindex(pd.MultiIndex.from_frame(t[["season", "day"]])).to_numpy(), index=t.index).fillna(0.0)


def qb_games(plays: pd.DataFrame, games: pd.DataFrame, box: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per quarterback per game: dropbacks and designed runs with their EPA relative to the league's average for
    each (``league_average``), and, from the box scores, ESPN's Total QBR (``qbr_rel``: QBR above the league's average
    times the plays it covers, ``qbr_n``)."""
    o = offense_plays(plays)
    d = o[(o["kind"] == "pass") & o["passer_id"].notna()]
    if "i" not in d:                      # play number within the game; without one, the rows' order
        d = d.assign(i=np.arange(len(d)))
    by = d.groupby("event_id")["epa"]
    lg = league_average(by.sum(), by.size(), games)
    keys = ["season", "event_id", "off", "passer_id"]
    q = d.groupby(keys).agg(db=("epa", "size"), epa=("epa", "sum"), name=("passer", "first"),
                            first_i=("i", "min")).reset_index()   # first_i: the play number of the first dropback
    q["epa_rel"] = q["epa"] - q["db"] * q["event_id"].map(lg)
    # designed runs by quarterbacks (scrambles are already dropbacks; college text doesn't flag them, so there they
    # count as runs)
    qbs = quarterbacks(d)
    r = o[(o["kind"] == "rush") & o["rusher_id"].isin(qbs if RUNS else set())]
    if "scramble" in r:
        r = r[~r["scramble"].fillna(False).astype(bool)]
    by = o[o["kind"] == "rush"].groupby("event_id")["epa"]
    lr = league_average(by.sum(), by.size(), games)
    rr = (r.groupby(["season", "event_id", "off", "rusher_id"]).agg(runs=("epa", "size"), run_epa=("epa", "sum"),
                                                                     rname=("rusher", "first"))
          .reset_index().rename(columns={"rusher_id": "passer_id"}))
    rr["run_rel"] = rr["run_epa"] - rr["runs"] * rr["event_id"].map(lr)
    q = q.merge(rr[keys + ["runs", "run_rel", "rname"]], on=keys, how="outer")
    q["name"] = q["name"].fillna(q.pop("rname"))
    for c in ("db", "epa", "epa_rel", "runs", "run_rel"):
        q[c] = q[c].fillna(0.0)
    q["db"] = q["db"].astype(int)
    q["qbr_n"], q["qbr_rel"] = 0.0, 0.0
    if box is not None and len(box) and "qbr" in box:
        b = box[box["qbr"].notna()].copy()
        col = lambda c: b[c].fillna(0) if c in b else 0.0  # noqa: E731  (college box scores have no sacks taken)
        b["n"] = col("pass_att") + col("sacked") + col("rush_att")
        b = b[(col("pass_att") + col("sacked") > 0) & (b["n"] > 0)]
        if len(b):
            b = b.assign(event_id=b["event_id"].astype(str), passer_id=b["athlete_id"].astype(str))
            lgq = league_average((b["qbr"] * b["n"]).groupby(b["event_id"]).sum(), b.groupby("event_id")["n"].sum(), games)
            b["rel"] = b["n"] * (b["qbr"] - b["event_id"].map(lgq))
            b = b.groupby(["event_id", "passer_id"])[["n", "rel"]].sum()
            idx = list(zip(q["event_id"].astype(str), q["passer_id"].astype(str)))
            q["qbr_n"] = b["n"].reindex(idx).fillna(0.0).to_numpy()
            q["qbr_rel"] = b["rel"].reindex(idx).fillna(0.0).to_numpy()
    q = q.merge(games[["event_id", "date"]], on="event_id")
    return q.sort_values(["date", "event_id"]).reset_index(drop=True)


class QBBook:
    """Running per-season totals for every quarterback, so a value can be read at any point in time."""

    def __init__(self, priors: dict | None = None, scale: float = QBR_SCALE):
        # pid -> season -> [plays, EPA above average, QBR plays, QBR above average x plays]
        self.tot: dict[str, dict[int, list[float]]] = defaultdict(dict)
        self.priors = priors or {}
        self.scale = scale

    def prior(self, pid) -> float:
        return self.priors.get(pid, PRIOR)

    def add(self, pid: str, season: int, plays: float, epa_rel: float, qbr_n: float = 0.0, qbr_rel: float = 0.0):
        t = self.tot[pid].setdefault(season, [0.0, 0.0, 0.0, 0.0])
        t[0] += plays
        t[1] += epa_rel
        t[2] += qbr_n
        t[3] += qbr_rel

    def value(self, pid: str | None, season: int) -> tuple[float, float]:
        """(shrunk EPA per play vs average, blended with QBR on the same scale; effective plays)"""
        prior = self.prior(pid)
        if pid is None or pid not in self.tot:
            return prior, 0.0
        n = e = nq = eq = 0.0
        for s, (a, b, c, d) in self.tot[pid].items():
            if s > season:
                continue
            w = DECAY ** (season - s)
            n, e, nq, eq = n + w * a, e + w * b, nq + w * c, eq + w * d
        v = (e + K_SHRINK * prior) / (n + K_SHRINK)
        if nq > 0 and W_QBR:
            vq = (eq / self.scale + K_SHRINK * prior) / (nq + K_SHRINK)
            v = (1 - W_QBR) * v + W_QBR * vq
        return v, n


def starters(qg: pd.DataFrame, by: str = "first") -> pd.DataFrame:
    """Each team's quarterback in each game. ``by="first"``: the one who took its first dropback, which is known at
    kickoff. ``by="most"``: the one with the most dropbacks, which is only known afterward. When a starter is hurt
    or benched early, the backup ends up with more, and a model told the backup "started" has been told how the
    game went. So a game's own inputs use "first", and the team's history going into later games uses "most" (the
    quarterback the team finished with is the better guess for next week). For "first", a trick play doesn't count
    (``quarterbacks``)."""
    q = qg[qg["db"] > 0]
    most = q.sort_values("db", ascending=False)
    if by == "most" or "first_i" not in q:
        return most.drop_duplicates(["event_id", "off"])
    first = q[q["passer_id"].isin(quarterbacks(q))].sort_values("first_i")
    return pd.concat([first, most]).drop_duplicates(["event_id", "off"])


def pregame(qg: pd.DataFrame, games: pd.DataFrame, priors: dict | None = None) -> tuple[pd.DataFrame, QBBook, dict]:
    """For every team-game: the starter, the starter's pre-game value, the recent-starter baseline, qb_delta, and qb_new.
    Also returns the book (values as of now) and each team's recent starter history."""
    book = QBBook(priors)
    st = {(r.event_id, r.off): r.passer_id for r in starters(qg).itertuples()}               # known at kickoff
    ended = {(r.event_id, r.off): r.passer_id for r in starters(qg, "most").itertuples()}   # known afterward
    by_game = {k: v for k, v in qg.groupby("event_id")}
    hist: dict[str, list[tuple[int, str]]] = defaultdict(list)   # team -> [(season, starter)]
    rows = []
    g = games[games["home_pts"].notna()].sort_values("date")
    # a whole day's games go in the book together. A team's old starter may be playing somewhere else at the same time.
    for _, today in g.groupby(_day(g["date"])):
        for r in today.itertuples():
            for team in (r.home_id, r.away_id):
                pid = st.get((r.event_id, team))
                v, n = book.value(pid, r.season)
                base = _recent(book, hist[team], r.season)[0] if hist[team] else v
                rows.append({"event_id": r.event_id, "team": team, "qb_id": pid, "qb_val": v, "qb_n": n, "qb_new": unproven(n),
                             "qb_base": base, "qb_delta": v - base if pid else 0.0})
        for r in today.itertuples():
            for x in by_game.get(r.event_id, pd.DataFrame()).itertuples():
                book.add(x.passer_id, r.season, x.db + x.runs, x.epa_rel + x.run_rel, x.qbr_n, x.qbr_rel)
            for team in (r.home_id, r.away_id):
                pid = ended.get((r.event_id, team))
                if pid:
                    hist[team].append((r.season, pid))
    return pd.DataFrame(rows), book, hist


def _recent(book: QBBook, h: list, season: int) -> tuple[float, float]:
    """The average value of a team's recent starters, and how unproven they are on average. ``h``: its history, (season,
    starter) for every start, oldest first."""
    h = h[-BASELINE_GAMES:]
    w = np.array([BASE_DECAY ** (len(h) - 1 - i) for i in range(len(h))])
    v = np.array([book.value(p, season) for _, p in h])
    return float((w * v[:, 0]).sum() / w.sum()), float((w * unproven(v[:, 1])).sum() / w.sum())


def baseline_now(book: QBBook, hist: dict, team: str, season: int) -> tuple[float, float]:
    """``_recent`` as of now. A team with no history gets the prior and a quarterback who has never played."""
    return _recent(book, hist[team], season) if hist.get(team) else (PRIOR, 1.0)


# ------------------------------------------------------------------ injured starters coming back
# A team's regular starter: at least REG_MIN of its last REG_GAMES starts, including the latest one before the injury.
REG_GAMES, REG_MIN = 8, 5
# Return times are measured on above-average regulars only. Below-average regulars who lose the job often never get it
# back that season (they were benched), and a player on the injury report wasn't benched.
RETURN_MIN_VAL = 0.0
RETURN_TAIL = 4         # from this many weeks out on, one pooled weekly return rate (few cases are out that long)
IR_MIN_WEEKS = 4        # injured reserve (and PUP, NFI) means at least four games out
IR_STATUSES = {"Injured Reserve", "Reserve/Injured", "Injured Reserve - Designated For Return",
               "Physically Unable to Perform", "Non Football Injury"}
SEASON_OVER = re.compile(r"season-ending|out for the season|for the (rest|remainder) of the season|"
                         r"miss the (rest|remainder) of the season", re.I)


def absences(qbp: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    """Every time a regular starter missed a game: how many calendar weeks until the starter started again that season
    (back=True), or until the team's last game of the season (back=False, still out). qb_val is the starter's value going into
    the last start before the absence."""
    g = games[games["home_pts"].notna()][["event_id", "date", "season"]]
    x = qbp[["event_id", "team", "qb_id", "qb_val"]].merge(g, on="event_id")
    x["date"] = pd.to_datetime(x["date"], utc=True)
    rows = []
    for team, d in x.sort_values("date").groupby("team"):
        ids = [i if isinstance(i, str) else None for i in d["qb_id"]]
        vals, dates, seas = d["qb_val"].tolist(), d["date"].tolist(), d["season"].tolist()
        for i in range(REG_GAMES, len(ids)):
            reg = ids[i - 1]
            if (reg is None or ids[i] is None or ids[i] == reg or seas[i - 1] != seas[i]
                    or ids[i - REG_GAMES:i].count(reg) < REG_MIN):
                continue
            later = [j for j in range(i + 1, len(ids)) if seas[j] == seas[i]]
            j = next((j for j in later if ids[j] == reg), None)
            if j is not None:
                weeks, back = max(1, round((dates[j] - dates[i]).days / 7)), True
            else:
                weeks, back = round((dates[later[-1]] - dates[i]).days / 7) if later else 0, False
            rows.append({"team": team, "season": seas[i], "qb_id": reg, "qb_val": vals[i - 1], "weeks": weeks,
                         "back": back})
    return pd.DataFrame(rows, columns=["team", "season", "qb_id", "qb_val", "weeks", "back"])


def return_curve(ab: pd.DataFrame, weeks: int = 30) -> np.ndarray:
    """P(back by k calendar weeks after the first missed game), k = 0..weeks. Kaplan-Meier on above-average regulars:
    a separate weekly rate for each of the first weeks, then one pooled rate from RETURN_TAIL weeks on."""
    a = ab[ab["qb_val"] > RETURN_MIN_VAL]
    k, back = a["weeks"].to_numpy(int), a["back"].to_numpy(bool)
    h = np.zeros(weeks + 1)
    for w in range(1, RETURN_TAIL):
        risk = (k >= w).sum()
        h[w] = ((k == w) & back).sum() / risk if risk else 0.0
    risk = np.clip(k - RETURN_TAIL + 1, 0, None).sum()          # weeks at risk, RETURN_TAIL weeks out and later
    h[RETURN_TAIL:] = (back & (k >= RETURN_TAIL)).sum() / risk if risk else 0.0
    return 1 - np.cumprod(1 - h)


def p_back(curve: np.ndarray, k_out: int, k: int, ir: bool = False) -> float:
    """P(a regular who first missed a game at week 0, and was still out at week k_out, is back by week k)."""
    def surv(w):
        w = int(min(max(w, 0), len(curve) - 1))
        if ir and w < IR_MIN_WEEKS:
            return 1.0
        s = 1 - float(curve[w])
        return s / (1 - float(curve[IR_MIN_WEEKS - 1])) if ir else s
    if k <= k_out:
        return 0.0
    s0 = surv(k_out)
    return float(1 - surv(k) / s0) if s0 > 0 else 0.0
