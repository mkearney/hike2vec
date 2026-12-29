"""End to end: ESPN -> tables -> EPA -> ratings -> features -> models -> current state -> site JSON.

Modes (python -m hike2vec <mode>):
  daily     refresh the current season, rebuild everything from cached history, retrain nothing heavy
  live      the same, used as games finish (identical here: an NFL refresh takes about a minute)
  train     daily + refit the expected-points model, the live game models, and in-game win probability
  backtest  train + season-ahead backtest of every model (re-chooses the blend weight and sigma)
  all       backtest + publish
  publish   re-export the site from the last run's cached state
"""
from __future__ import annotations

import datetime as dt
import json
import pickle
import re

import numpy as np
import pandas as pd

from . import (epa, espn, features, grades, model, model_cards, parse, players, playoffs, qb, ratings, roster, style,
               talent, weather, winprob)
from .config import (ARTIFACTS, COLLEGE, FIRST_SEASON, FIRST_TRAIN_SEASON, HIST, PROC, current_season, regular_weeks,
                     today)
from .lines import apply_close, update_totals
from .teamcolors import college_colors

STATE = PROC / "state.pkl"
FORECASTS = HIST / "forecasts.parquet"
LINES = HIST / "lines.parquet"
INJ_OUT = {"Out", "Injured Reserve", "Doubtful", "Suspended", "Physically Unable to Perform", "Non Football Injury",
           "Reserve/Injured", "Injured Reserve - Designated For Return"}


def log(*a):
    print(f"[{dt.datetime.now():%H:%M:%S}]", *a, flush=True)


# ------------------------------------------------------------------ data
MEMBERS: dict[int, dict[str, dict]] = {}        # college: season -> team id -> level and conference
# college: an FCS team's starting point and regression target, in points vs an average FBS team (from every
# FBS-FCS game since 2008: the FBS team wins by about 30 at home and 27 on a neutral field)
LEVEL_MEAN = {"FBS": 0.0, "FCS": -25.0}


def refresh(seasons: range, offline: bool = False, upgrade: bool = False) -> dict[int, list[dict]]:
    """Schedules, new game summaries and parsed tables for each season. With `upgrade` (the daily run, not the live
    one), also fetch again a batch of summaries saved in an older format (espn.upgrade_summaries)."""
    events = {}
    budget = espn.UPGRADE_PER_RUN if upgrade else 0
    for s in reversed(seasons):          # the newest season first: it counts most in today's ratings
        u = espn.upgrade_summaries(s, budget)
        budget -= u
        if u:
            log(f"  {s}: fetched {u} older game summaries again for fields added since")
    for s in seasons:
        events[s] = espn.schedule(s, refresh=False if offline else None)
        if COLLEGE:
            m = MEMBERS[s] = espn.members(s, refresh=False if offline else None)
            if not m and s == seasons.stop - 1 and s - 1 in MEMBERS:   # before ESPN posts the new season's standings
                m = MEMBERS[s] = MEMBERS[s - 1]
            events[s] = [e for e in events[s] if e["home_id"] in m and e["away_id"] in m or
                         (e["stype"] == 3 or "championship" in str(e.get("note") or "").lower()) and not e["completed"]]
        if offline:
            if not parse.up_to_date(s):   # a parser fix since the last parse: re-parse from the cached summaries
                parse.parse_season(s, events[s])
            continue
        n = espn.fetch_summaries([e for e in events[s] if not COLLEGE or (e["home_id"] in MEMBERS[s] and e["away_id"] in MEMBERS[s])])
        if n:
            log(f"  {s}: fetched {n} new game summaries")
        parse.parse_season(s, events[s])
    return events


def league_teams(season: int) -> list[str]:
    """The teams the site rates: the 32 NFL clubs, or every Division I (FBS and FCS) team this season."""
    if not COLLEGE:
        return playoffs.TEAMS
    return sorted(MEMBERS.get(season) or MEMBERS[max(MEMBERS)])


def level_prior(teams_by_season: dict[int, dict[str, dict]]) -> dict[str, dict[int, float]]:
    """College: team -> season -> its level's average that season (0 for FBS, LEVEL_MEAN["FCS"] for FCS). Per season,
    so a team that changed level (19 since 2008) is rated at the level it had then (ratings.level)."""
    out: dict[str, dict[int, float]] = {}
    for s in sorted(teams_by_season):
        for t, m in teams_by_season[s].items():
            out.setdefault(t, {})[s] = LEVEL_MEAN.get(m["level"], LEVEL_MEAN["FCS"])
    return out


def _neutral(g: pd.DataFrame) -> pd.Series:
    """NFL: ESPN's neutral flag, plus the games played away from the home team's city without one (geo.moved)."""
    from . import geo
    return g["neutral"].astype(bool) | np.array([geo.moved(h, s, c) for h, s, c in zip(g["home_id"], g["season"], g["city"])], bool)


def load_games(events: dict[int, list[dict]], seasons) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Finished games (parsed summaries) and every unplayed game of the current season (from the schedule)."""
    G = parse.load("games", seasons)
    if COLLEGE:   # Division I against Division I only
        d1 = np.array([h in MEMBERS.get(s, {}) and a in MEMBERS.get(s, {}) for h, a, s in zip(G["home_id"], G["away_id"], G["season"])], bool)
        G = G[d1].reset_index(drop=True)
    else:
        G["neutral"] = _neutral(G)
    if "note" not in G:
        G["note"] = None
    sched = pd.DataFrame([e for s in seasons for e in events.get(s, [])])
    sched["round"] = [espn.round_of(st, w, n) for st, w, n in zip(sched["stype"], sched["week"], sched["note"])]
    done_ids = set(G["event_id"])
    up = sched[~sched["event_id"].isin(done_ids) & ~sched["completed"] & (sched["season"] == max(seasons))].copy()
    # canceled and postponed games, and anything still unplayed days after its date, aren't coming
    stale = pd.to_datetime(up["date"], utc=True, errors="coerce") < pd.Timestamp(espn.now_utc()) - pd.Timedelta(days=3)
    up = up[~up["status"].astype(str).str.contains("CANCEL|POSTPONE|FORFEIT", na=False) & ~stale]
    if not COLLEGE:
        up["neutral"] = _neutral(up)
    up["home_pts"] = np.nan
    up["away_pts"] = np.nan
    up["ot"] = False
    # sched lines for upcoming games, stored so the benchmark grows over time
    keep = ["event_id", "season", "stype", "week", "round", "note", "date", "home_id", "away_id", "home_abbr", "away_abbr",
            "home_pts", "away_pts", "neutral", "city", "state", "venue", "home_line", "total_line", "line_provider", "ot"]
    up = up[[c for c in keep if c in up]]
    # TBD playoff slots have placeholder team ids; drop them
    T = set(league_teams(max(seasons)))
    up = up[up["home_id"].isin(T) & up["away_id"].isin(T)]
    return G, up


def store_lines(G: pd.DataFrame, up: pd.DataFrame) -> pd.DataFrame:
    """Closing lines: from summaries (pickcenter) and from schedule odds captured before kickoff, kept in history/."""
    old = pd.read_parquet(LINES) if LINES.exists() else pd.DataFrame(columns=["event_id", "home_line", "total_line", "line_provider"])
    new = pd.concat([G[["event_id", "home_line", "total_line", "line_provider"]],
                     up[["event_id", "home_line", "total_line", "line_provider"]]], ignore_index=True)
    new = new[new["home_line"].notna()]
    allx = pd.concat([old, new], ignore_index=True).drop_duplicates("event_id", keep="last")
    allx["event_id"] = allx["event_id"].astype(str)
    allx = apply_close(allx)  # sportsbook closes where the pickcenter line is an opener or garbled
    allx.to_parquet(LINES, index=False)
    return allx


ROSTERS = HIST / "rosters"


def store_rosters(rost: list[dict], season: int, day: dt.date | None = None) -> pd.DataFrame:
    """Every team's roster as ESPN lists it today, kept in history/<league>/rosters/<season>.parquet: one row per
    team and player with the first and last day the player was seen there. ESPN serves only today's rosters, so this is the
    only way to know later who was on a team before a season started (returning production, transfers, opt-outs).
    The daily refresh runs year-round, so the August rosters are in it."""
    day = day or today()
    path = ROSTERS / f"{season}.parquet"
    cols = ["team_id", "athlete_id", "name", "pos", "jersey", "exp", "status", "first_seen", "last_seen", "days"]
    old = pd.read_parquet(path) if path.exists() else pd.DataFrame(columns=cols)
    if not rost:
        return old
    new = pd.DataFrame(rost).rename(columns={"id": "athlete_id"})
    new = new[new["athlete_id"].notna() & (new["athlete_id"] != "None")].drop_duplicates(["team_id", "athlete_id"])
    new = new.assign(team_id=new["team_id"].astype(str), athlete_id=new["athlete_id"].astype(str), first_seen=day,
                     last_seen=day, days=1)
    for c in ("name", "pos", "jersey", "exp", "status"):
        new[c] = new[c].astype(str).where(new[c].notna(), None) if c in new else None
    new = new[cols]
    if len(old):
        old = old.assign(first_seen=pd.to_datetime(old["first_seen"]).dt.date, last_seen=pd.to_datetime(old["last_seen"]).dt.date)
        key = ["team_id", "athlete_id"]
        both = old.merge(new[key + ["name", "pos", "jersey", "exp", "status"]], on=key, how="outer", suffixes=("", "_new"),
                         indicator=True)
        seen = both["_merge"] != "left_only"
        fresh = both["_merge"] == "right_only"
        for c in ("name", "pos", "jersey", "exp", "status"):   # keep the latest listing
            both[c] = both[c + "_new"].where(seen, both[c])
        counted = seen & (pd.to_datetime(both["last_seen"]).dt.date != day)
        both["first_seen"] = both["first_seen"].where(~fresh, day)
        both["last_seen"] = both["last_seen"].where(~seen, day)
        both["days"] = np.where(fresh, 1, both["days"].fillna(0) + counted.astype(int)).astype(int)
        new = both[cols]
    ROSTERS.mkdir(parents=True, exist_ok=True)
    new = new.sort_values(["team_id", "athlete_id"]).reset_index(drop=True)
    new.to_parquet(path, index=False)
    return new


# ------------------------------------------------------------------ current state helpers
def team_meta(G: pd.DataFrame, events: dict) -> dict:
    """Current names, abbreviations, colors and logos from the latest summaries. College: ``conf`` holds the level
    (FBS or FCS) and ``div`` the conference, the same two tiers the NFL's conference and division fill."""
    meta = {}
    seasons = sorted(events)
    teams = league_teams(max(seasons))
    for s in reversed(seasons):
        files = sorted((espn.RAW / "summaries" / str(s)).glob("*.json.gz"))
        for f in (files if COLLEGE else files[-80:]):
            from .http import read_gz
            js = read_gz(f)
            for t in js["teams"]:
                if t["id"] not in meta:
                    meta[t["id"]] = {"id": t["id"], "abbr": t["abbr"], "name": t["name"], "team": t["nickname"],
                                     "location": t["location"], "color": t.get("color"), "alt": t.get("alt"),
                                     "logo": t.get("logo")}
        if all(t in meta for t in teams):
            break
    if COLLEGE:
        cur = MEMBERS.get(max(seasons)) or {}
        meta = {t: m for t, m in meta.items() if t in cur}
        # the site keys college teams by school ("Ohio State"), made unique where two share a name
        seen: dict[str, int] = {}
        for m in meta.values():
            seen[m["location"]] = seen.get(m["location"], 0) + 1
        for t, m in meta.items():
            m["team"] = m["location"] if seen[m["location"]] == 1 else f"{m['location']} ({m['abbr']})"
            m["conf"] = cur[t]["level"]
            m["div"] = cur[t]["conf"]
            m["color"], m["alt"] = college_colors(t, m["color"], m["alt"])
        return meta
    for m in meta.values():
        m["conf"] = playoffs.CONF.get(m["id"])
        m["div"] = playoffs.DIV.get(m["id"])
    return meta


def slug(s: str) -> str:
    import re
    return re.sub(r"[^a-z0-9]+", "-", str(s).lower()).strip("-")


WILL_START = re.compile(r"\b(will|expected to|set to|is slated to|slated to|is in line to|in line to) (make the |get the )?start", re.I)
NOT_START = re.compile(r"\b(won't|will not|not expected to|isn't expected to|unlikely to) (make the |get the )?start", re.I)


def project_starters(book: qb.QBBook, hist: dict, injuries: list[dict], qg: pd.DataFrame, season: int,
                     depth: dict, teams: list[str], rosters: dict[str, set] | None = None,
                     practice: dict[str, str] | None = None) -> dict[str, dict]:
    """Expected starting quarterback per team for the next game.

    In order: a quarterback ESPN's latest report says will start; the regular back from injury (the depth chart's QB1,
    healthy, with more starts this season than the fill-in); the latest starter, if still on the roster and not
    listed out; the depth chart; whoever has thrown the most this season. With rosters (team -> athlete ids) a
    player no longer on the team is never picked, so a release or trade can't leave a stale starter.

    A Questionable listing leaves the next game's starter uncertain. If the pick is listed Questionable (and no
    report names that player the starter), the pick starts with probability qb.p_questionable and the next quarterback in
    line otherwise. If the regular coming back is listed Questionable, the fill-in stays the pick and the regular starts
    with that probability. It depends on how much the player practiced (``practice``: athlete id -> full, limited, or
    none, from roster.practice) when that's known. Either way ``alt_id``, ``alt_val``, ``alt_delta``, ``alt_new`` and ``p_alt`` (the
    other quarterback's chance to start) describe the second scenario."""
    out_ids = {i["id"] for i in injuries if i.get("status") in INJ_OUT}
    status = {i["id"]: i.get("status") for i in injuries}
    names = qg.groupby("passer_id")["name"].last().to_dict()
    now = pd.Timestamp(espn.now_utc())
    res = {}
    for team in teams:
        roster = (rosters or {}).get(team)
        on_team = (lambda c: c in roster) if roster else (lambda c: True)  # noqa: E731
        h = hist.get(team, [])
        notes = sorted((i for i in injuries if i.get("team_id") == team and i.get("pos") == "QB" and i.get("detail")),
                       key=lambda i: str(i.get("date") or ""), reverse=True)
        named = [i["id"] for i in notes if WILL_START.search(i["detail"]) and not NOT_START.search(i["detail"])
                 and (not i.get("date") or now - pd.Timestamp(i["date"]) < pd.Timedelta(days=8))]
        cand = named[:1]
        # the regular back from injury: the depth chart's QB1, if that QB has started more games this season than the
        # latest starter and isn't listed out, gets the job back from the fill-in. Listed Questionable, the QB1 is the second
        # scenario instead: regulars in that spot usually don't start.
        d1 = (depth.get(team) or [{}])[0].get("id")
        starts = pd.Series([p for s_, p in h if s_ == season]).value_counts()
        returning = None
        if (d1 and h and d1 != h[-1][1] and starts.get(d1, 0) > starts.get(h[-1][1], 0)
                and d1 not in out_ids and on_team(d1)):
            if status.get(d1) == "Questionable":
                returning = d1
            else:
                cand.append(d1)
        if h:
            cand.append(h[-1][1])
        cand += [a["id"] for a in depth.get(team, [])]
        cur = qg[(qg["season"] == season) & (qg["off"] == team) & (qg["db"] > 0)].groupby("passer_id")["db"].sum().sort_values(ascending=False)
        cand += list(cur.index)
        last = h[-1][1] if h else None
        ok = [c for c in cand if c not in out_ids and on_team(c)]
        pick = ok[0] if ok else (cand[0] if cand else None)
        v, n = book.value(pick, season)
        base, base_new = qb.baseline_now(book, hist, team, season)
        gone = bool(last and roster and last not in roster)
        res[team] = {"qb_id": pick, "qb_name": names.get(pick), "qb_val": v, "qb_n": n, "qb_base": base,
                     "qb_delta": v - base if pick else 0.0, "qb_new": qb.unproven(n), "base_new": base_new,
                     "usual_id": last, "usual_name": names.get(last),
                     "usual_status": "no longer on the roster" if gone else (status.get(last) if last else None),
                     "changed": bool(pick and last and pick != last), "qb_status": status.get(pick)}
        alt, p_alt = None, 0.0
        if returning and pick and returning != pick:
            alt, p_alt = returning, qb.p_questionable(True, (practice or {}).get(returning))
        elif pick and status.get(pick) == "Questionable" and not (named and named[0] == pick):
            alt = next((c for c in ok if c != pick), None)
            p_alt = 1 - qb.p_questionable(False, (practice or {}).get(pick)) if alt else 0.0
        if alt:
            av, an = book.value(alt, season)
            res[team].update({"alt_id": alt, "alt_name": names.get(alt), "alt_val": av, "alt_delta": av - base,
                              "alt_new": qb.unproven(an), "alt_status": status.get(alt), "p_alt": p_alt})
        # the regular starter, if hurt and someone else is expected to start: the season simulation gives the regular a
        # chance of coming back each week (qb.p_back). A healthy regular who isn't starting was benched: no comeback.
        reg, missed = _regular_out(h, season)
        if (reg and pick and reg != pick and on_team(reg) and status.get(reg) not in (None, "Active", "Suspended")):
            rv, _ = book.value(reg, season)
            detail = " ".join(i["detail"] for i in notes if i["id"] == reg)
            res[team].update({"reg_id": reg, "reg_name": names.get(reg), "reg_status": status.get(reg),
                              "reg_val": rv, "reg_delta": rv - base, "reg_missed": missed,
                              "reg_ir": status.get(reg) in qb.IR_STATUSES, "reg_done": bool(qb.SEASON_OVER.search(detail)),
                              "named": bool(named) and named[0] == pick})
    return res


def _regular_out(h: list[tuple[int, str]], season: int) -> tuple[str | None, int]:
    """(the team's regular starter, games missed in a row) if the starter has missed its latest games this season.
    A QB is the regular with qb.REG_MIN of the team's qb.REG_GAMES starts up to that QB's last one."""
    ids = [p for _, p in h]
    for m in range(1, len(ids) - qb.REG_GAMES + 1):
        if h[-m][0] != season:          # an absence that started before this season doesn't count
            break
        reg = ids[-m - 1]
        if reg in ids[-m:]:
            continue
        if ids[len(ids) - m - qb.REG_GAMES:len(ids) - m].count(reg) >= qb.REG_MIN:
            return reg, m
    return None, 0


def team_states(snap_now: pd.DataFrame, finals: pd.DataFrame, season: int, elo_now: dict, kal: dict,
                starters: dict, wk_now: int, teams: list[str], talent: dict | None = None,
                roster_now: dict | None = None, form: dict | None = None) -> pd.DataFrame:
    """Every team's current feature vector (the inputs of a game played now, at a neutral site, on normal rest).
    ``form``: the play, scoring, and pace ratings' states (ratings.from_plays), and in college each team's experience and
    the season Elo's state (ratings.season_elo)."""
    f = finals[finals["season"] == season - 1].set_index("team")
    s = snap_now.set_index("team")
    prior = kal.get("prior", {})
    rows = []
    for t in teams:
        r = {"team": t}
        for c in features.CUR:
            r[c] = float(s.loc[t, c]) if t in s.index else 0.0
            r["p_" + c] = float(f.loc[t, c]) if t in f.index else 0.0
        r["gp"] = float(s.loc[t, "gp"]) if t in s.index else 0.0
        mu = ratings.level(prior, t, season)
        r["elo"] = float(elo_now.get(t, 1505.0 + 25 * mu))
        r["kal"], r["kal_sd"] = ratings.latest(kal, t, season, wk_now)
        for c in ("play", "scoring", "pace"):
            r[c] = ratings.latest(form[c], t, season, wk_now)[0] if form else 0.0
        r["exp"] = (form or {}).get("exp", {}).get(t, np.nan)
        if form and "elo_season" in form:
            e = form["elo_season"]
            r["elo_season"] = e["now"].get(t, mu) if e["season"] == season else mu       # everyone starts over
        st = starters.get(t, {})
        r["qb_val"] = st.get("qb_val", qb.PRIOR)
        r["qb_delta"] = st.get("qb_delta", 0.0)
        r["qb_new"] = st.get("qb_new", 1.0)
        r["rest"], r["travel"] = 7.0, 0.0
        r["talent"] = float((talent or {}).get(t, 0.0))
        r["locked"] = 0.0
        rv = roster_now or {}
        r["roster"] = float(rv.get(t, np.mean(list(rv.values())) if rv else 0.0))
        rows.append(r)
    return pd.DataFrame(rows)


def pair_table(states: pd.DataFrame, pairs: list[tuple[str, str]], home, playoff, wk, travel=None,
               states_b: pd.DataFrame | None = None) -> pd.DataFrame:
    """Feature rows for (a, b) pairs; the b side comes from states_b when given (another quarterback situation)."""
    S = states.set_index("team")
    SB = S if states_b is None else states_b.set_index("team")
    A = S.loc[[a for a, _ in pairs]].reset_index().add_prefix("a_")
    B = SB.loc[[b for _, b in pairs]].reset_index().add_prefix("b_")
    t = pd.concat([A, B], axis=1)
    t["home"] = np.broadcast_to(np.asarray(home, float), len(t)).copy()
    t["playoff"] = float(playoff)
    t["wk"] = float(wk)
    if travel is not None:
        t["b_travel"] = travel
    return t


def blend_predict(M: dict, meta: dict, t: pd.DataFrame) -> np.ndarray:
    return meta["w_net"] * M["net"].predict(t) + (1 - meta["w_net"]) * M["linear"].predict(t)


def margin_matrices(M, meta, states: pd.DataFrame, season: int, wk: int, T: list[str],
                    states_b: pd.DataFrame | None = None) -> dict[str, np.ndarray]:
    """Expected margin of row team vs column team; columns use states_b when given."""
    from . import geo
    pairs = [(a, b) for a in T for b in T]
    trav = np.array([geo.miles(geo.home_loc(b, season), geo.home_loc(a, season)) / 1000 for a, b in pairs])
    out = {}
    trav = np.nan_to_num(trav)
    for key, home, po, w, tr in (("reg_home", 1.0, 0, wk, trav), ("reg_neutral", 0.0, 0, wk, None),
                                 ("post_home", 1.0, 1, regular_weeks(season) + 2, trav),
                                 ("post_neutral", 0.0, 1, regular_weeks(season) + 4, None)):
        t = pair_table(states, pairs, home, po, w, tr, states_b)
        out[key] = blend_predict(M, meta, t).reshape(len(T), len(T))
        np.fill_diagonal(out[key], 0.0)
    return out


# ------------------------------------------------------------------ the run
def run(mode: str = "daily"):
    S_now = current_season()
    seasons = range(FIRST_SEASON, S_now + 1)
    log(f"hike2vec {mode}: seasons {seasons.start}-{seasons.stop - 1}")
    events = refresh(seasons, offline=mode == "publish", upgrade=mode == "daily")
    G, up = load_games(events, seasons)
    lines = store_lines(G, up)
    G = G.drop(columns=["home_line", "total_line", "line_provider"]).merge(lines, on="event_id", how="left")
    if not COLLEGE and mode in ("daily", "train", "backtest", "all"):
        # opening and closing totals for this season's finished games (lines.update_totals), for the edge layer
        try:
            n = update_totals(G, S_now)
            if n:
                log(f"  fetched {n} odds lists")
        except Exception as e:
            log(f"  odds lists: {e!r}")
    log(f"  {len(G)} finished games, {len(up)} upcoming")
    teams_now = league_teams(S_now)
    prior = level_prior(MEMBERS) if COLLEGE else None
    if COLLEGE:
        from . import geo
        geo.set_college_homes(pd.concat([G, up], ignore_index=True))

    P = parse.load("plays", seasons)
    P = epa.prepare(P, G)
    ep_model = epa.load_model()
    if ep_model is None or epa.stale() or mode in ("train", "backtest", "all"):
        log("  fitting expected points")
        ep_model = epa.fit(P)
    P = epa.add_epa(P, ep_model)

    fcs = {(s, t) for s, m in MEMBERS.items() for t, v in m.items() if v["level"] != "FBS"} if COLLEGE else None
    tg = ratings.team_games(G, P, fcs)
    snaps, finals = ratings.snapshots(tg)
    if COLLEGE:
        finals = ratings.fill_finals(finals, MEMBERS)
    elo_pre, elo_R = ratings.elo(G, prior)
    kal_pre, kal = ratings.kalman(G, prior=prior)
    # the play grade, scoring, and pace ratings, and in college each team's experience and season Elo
    fp = ratings.from_plays(G, grades.game_grades(G, P), prior)
    form_pre, form = {k: v[0] for k, v in fp.items()}, {k: v[1] for k, v in fp.items()}
    if COLLEGE:
        form_pre["exp"], form["exp"] = grades.experience(parse.load("players", seasons), G, S_now)
        form_pre["elo_season"], form["elo_season"] = ratings.season_elo(G, prior)
    qg = qb.qb_games(P, G, parse.load("players", seasons))
    qbp, book, hist = qb.pregame(qg, G, qb.draft_priors())
    # how fast injured regular starters come back (NFL; college has no league-wide injury report)
    qb_return = None if COLLEGE else qb.return_curve(qb.absences(qbp, G))
    # college: recruiting talent over the last four classes (talent.py)
    tal = talent.table(seasons) if COLLEGE else None
    tal_now = dict(zip(tal.loc[tal["season"] == S_now, "team"], tal.loc[tal["season"] == S_now, "talent"])) if tal is not None else {}
    # NFL: healthy roster value for every game, and each team's latest (roster.py)
    allG0 = pd.concat([G, up], ignore_index=True)
    ros = None if COLLEGE else roster.event_values(allG0, seasons)
    ros_now = {} if COLLEGE else roster.latest(allG0, S_now)
    locks = None if COLLEGE else playoffs.final_week_locks(allG0)
    log("  ratings, Elo, Kalman and quarterbacks done")

    # current-week snapshot (all finished games of the current season) for every week still to come
    cur_games = tg[tg["season"] == S_now]
    low = {t for t, m in MEMBERS.get(S_now, {}).items() if m["level"] != "FBS"}
    snap_now = ratings.solve(cur_games, teams_now, ratings.decay(cur_games["wk"], cur_games["wk"].max() + 1), low) if len(cur_games) else pd.DataFrame(
        {"team": teams_now, **{c: 0.0 for c in features.CUR}, "gp": 0})
    lg_mu = snap_now.attrs.get("mu", 21.5)
    hfa_pts = snap_now.attrs.get("hfa", 1.5)
    allG = pd.concat([G, up], ignore_index=True)
    allG["wk"] = ratings.week_index(allG)
    fut = allG[allG["home_pts"].isna() & (allG["season"] == S_now)]
    extra = []
    for wk in sorted(fut["wk"].unique()):
        x = snap_now.copy()
        x["season"], x["wk"] = S_now, wk
        extra.append(x)
    snaps_all = pd.concat([snaps] + extra, ignore_index=True).drop_duplicates(["season", "wk", "team"], keep="first")

    # injuries, depth charts, projected starters
    inj = espn.injuries() if mode != "publish" else []
    depth = espn.depth_qbs(teams_now, S_now) if mode != "publish" else {}
    rost = espn.rosters(teams_now) if mode != "publish" else []
    if mode != "live" and mode != "publish":
        store_rosters(rost, S_now)
    rosters: dict[str, set] = {}
    for r in rost:
        rosters.setdefault(r["team_id"], set()).add(r["id"])
    asks = any(i.get("pos") == "QB" and i.get("status") == "Questionable" for i in inj)
    practice = roster.practice(up, S_now) if asks and not COLLEGE else {}
    starters = project_starters(book, hist, inj, qg, S_now, depth, teams_now, rosters, practice)
    season_rolled = bool(len(G)) and G["season"].max() < S_now
    elo_now = ratings.elo_now(elo_R, season_rolled, prior, S_now)

    # pre-game values for upcoming games
    up_elo = pd.DataFrame({"event_id": up["event_id"], "elo_h": up["home_id"].map(elo_now), "elo_a": up["away_id"].map(elo_now)})
    wk_now = int(fut["wk"].min()) if len(fut) else regular_weeks(S_now) + 5
    st0 = team_states(snap_now, finals, S_now, elo_now, kal, starters, wk_now, teams_now, tal_now, ros_now, form).set_index("team")
    up_kal = pd.DataFrame({"event_id": up["event_id"], "kal_h": up["home_id"].map(st0["kal"]), "kal_a": up["away_id"].map(st0["kal"]),
                           "kal_sd_h": up["home_id"].map(st0["kal_sd"]), "kal_sd_a": up["away_id"].map(st0["kal_sd"])})
    up_qb = pd.concat([pd.DataFrame({"event_id": up["event_id"], "team": up[c],
                                     "qb_id": up[c].map(lambda t: starters.get(t, {}).get("qb_id")),
                                     "qb_val": up[c].map(lambda t: starters.get(t, {}).get("qb_val", qb.PRIOR)),
                                     "qb_delta": up[c].map(lambda t: starters.get(t, {}).get("qb_delta", 0.0)),
                                     "qb_new": up[c].map(lambda t: starters.get(t, {}).get("qb_new", 1.0))})
                       for c in ("home_id", "away_id")], ignore_index=True)
    form_all = {c: pd.concat([pre, pd.DataFrame({"event_id": up["event_id"], "h": up["home_id"].map(st0[c]),
                                                 "a": up["away_id"].map(st0[c])})]) for c, pre in form_pre.items()}
    sides = features.side_frame(allG, snaps_all, finals, pd.concat([elo_pre, up_elo]), pd.concat([kal_pre, up_kal]),
                                pd.concat([qbp, up_qb], ignore_index=True), tal, ros, locks, form_all)
    T = features.game_table(allG, sides)
    # roofs and kickoff weather (observed, forecast, or the venue's normals) for the totals model, and in college
    # the linear game model
    T = weather.attach(T, weather.game_weather(allG, events, offline=mode == "publish"))
    lgt = G.assign(t=G["home_pts"] + G["away_pts"]).groupby("season")["t"].mean()
    T["lg_total"] = T["season"].map(lambda s: lgt.get(s - 1, lgt.get(s, 44.0)))
    log(f"  modelling table: {len(T)} games")

    # models
    M, meta = model.load_live()
    bt_path = ARTIFACTS / "backtest.pkl"
    if mode in ("backtest", "all") or not bt_path.exists():
        log("  season-ahead backtest")
        bt = model.backtest(T, S_now - 1)
        bt, bmeta = model.add_blend(bt)
        bt.to_pickle(bt_path)
        summ = model.summarize(bt, model.sigma_line(bt))
        (ARTIFACTS / "backtest.json").write_text(json.dumps(summ, indent=1, default=str))
        (ARTIFACTS / "ablation.json").write_text(json.dumps(model.ablation(bt), indent=1))
        model_cards.stamp("game_backtest")
        from . import edge          # what our forecasts say beyond the betting line (edge.py); never a model input
        e = edge.run()
        log("  edge model: " + ", ".join(f"{m} b {e[m]['b']:.2f}" for m in ("spread", "total") if m in e))
        meta = {**(meta or {}), **bmeta}
    if M is None or mode in ("train", "backtest", "all"):
        log("  training live models")
        done = T[T["margin"].notna() & (T["season"] >= FIRST_TRAIN_SEASON)]
        M = model.fit_all(done)
        bt = pd.read_pickle(bt_path)
        _, bm = model.add_blend(bt)
        meta = {**bm, "n_train": int(len(done)), "trained": str(today())}
        model.save_live(M, meta)
        model_cards.stamp("game_models")
    # in-game win probability: the live game page runs it in the browser, with expected points (a refit EP model
    # leaves it not ready, since EP is one of its inputs)
    if mode in ("train", "backtest", "all") or not winprob.ready():
        log("  in-game win probability")
        winprob.train(P, G, ep_model, run_backtest=mode in ("backtest", "all"))
    # season-ahead model for this season's finished games (forecasts made without those games)
    ahead_path = ARTIFACTS / f"ahead_{S_now}.pkl"
    if ahead_path.exists() and mode not in ("train", "backtest", "all"):
        M_ahead = pickle.loads(ahead_path.read_bytes())
    else:
        M_ahead = model.fit_all(T[T["margin"].notna() & (T["season"] >= FIRST_TRAIN_SEASON) & (T["season"] < S_now)])
        ahead_path.write_bytes(pickle.dumps(M_ahead))
    sigma = meta["sigma"]

    state = dict(mode=mode, S_now=S_now, G=G, up=up, P=P, T=T, tg=tg, snaps=snaps, finals=finals, snap_now=snap_now,
                 lg_mu=lg_mu, hfa_pts=hfa_pts, elo_now=elo_now, kal=kal, qg=qg, qbp=qbp, book=book, hist=hist,
                 starters=starters, qb_return=qb_return, inj=inj, M=M, M_ahead=M_ahead, meta=meta, sigma=sigma, wk_now=wk_now, events=events,
                 teams=teams_now, members=MEMBERS, rosters=rost, talent=tal_now, roster_now=ros_now, form=form)
    from . import export
    export.publish(state)
    log("done")
