"""Site JSON (docs/<league>/data/) from the pipeline's current state."""
from __future__ import annotations

import datetime as dt
import json
import re

import numpy as np
import pandas as pd

from . import cfp, contracts, defenders, edge, espn, model, players, playoffs, qb, style
from .config import ARTIFACTS, COLLEGE, ESPN_SLUG, HIST, SITE_DATA, regular_weeks
from .features import TEAM_FEATS
from .pipeline import (FORECASTS, blend_predict, log, margin_matrices, pair_table, slug, team_meta,
                       team_states)

ROUND_LABEL = {1: "Wild Card", 2: "Divisional", 3: "Conference", 4: "Super Bowl"}


def week_label(season: int, wk: int) -> str:
    rw = regular_weeks(season)
    if COLLEGE:
        return f"Week {wk}" if wk <= rw else "Bowls and playoff" if wk <= rw + 4 else "Offseason"
    return f"Week {wk}" if wk <= rw else ROUND_LABEL.get(wk - rw, "Offseason")


def _r(x, d=3):
    if x is None:
        return None
    try:
        if isinstance(x, (float, np.floating)) and not np.isfinite(x):
            return None
        return round(float(x), d)
    except (TypeError, ValueError):
        return None


PARTS = ("elo", "points", "kalman", "linear", "net")


def forecast_parts(M: dict, t: pd.DataFrame, w_net: float, now: dt.datetime) -> dict:
    """parts.json: every game model's margin for the upcoming games, from the home side and keyed by ESPN event. The
    site never loads it. hoop2vec's market.py saves it with every line snapshot, so the live record can test which
    model's gap from the line carries the edge (research/bet_filter.md in hoop2vec: in the backtest it's the linear
    model's). The margins are for the quarterbacks the site shows; a Questionable starter's mix is in the blend only."""
    games = {}
    if len(t):
        P = {k: np.asarray(M[k].predict(t), float) for k in PARTS if k in M}
        for i, eid in enumerate(t["event_id"].astype(str)):
            games[eid] = {k: _r(v[i], 2) for k, v in P.items()}
    return {"updated": now.strftime("%Y-%m-%d %H:%M UTC"), "w_net": _r(w_net, 3), "side": "home", "games": games}


def clean(o):
    """JSON-safe: NaN/inf -> null, numpy scalars -> Python."""
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return float(o) if np.isfinite(o) else None
    if o is pd.NA or o is pd.NaT:
        return None
    return o


def write(name: str, obj):
    p = SITE_DATA / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(clean(obj), separators=(",", ":"), ensure_ascii=False, allow_nan=False, default=str))


def _record(G: pd.DataFrame, team: str, stype=2):
    g = G[(G["stype"] == stype) & ((G["home_id"] == team) | (G["away_id"] == team)) & G["home_pts"].notna()]
    m = np.where(g["home_id"] == team, g["home_pts"] - g["away_pts"], g["away_pts"] - g["home_pts"])
    return int((m > 0).sum()), int((m < 0).sum()), int((m == 0).sum())


def pregame_rows(t: pd.DataFrame, now) -> np.ndarray:
    """Which unfinished games haven't kicked off yet. A game in progress is still unfinished, and a run during it
    would otherwise replace its pre-kickoff forecast with one made after kickoff (22 of the NFL's first 107 stored
    forecasts in 2026). The finished game would then fall back to the season-ahead forecast."""
    kick = pd.to_datetime(t["date"], utc=True, errors="coerce")
    return (kick > pd.Timestamp(now)).to_numpy()


def _edge_total_b() -> float | None:
    """The totals b from artifacts/<league>/edge.json, or None before the edge layer has been fit."""
    p = ARTIFACTS / "edge.json"
    try:
        return float(json.loads(p.read_text())["total"]["b"])
    except (OSError, KeyError, TypeError, ValueError):
        return None


def store_forecasts(rows: pd.DataFrame):
    """Keep each game's latest pre-kickoff forecast (history/<league>/forecasts.parquet)."""
    old = pd.read_parquet(FORECASTS) if FORECASTS.exists() else pd.DataFrame()
    allx = pd.concat([old, rows], ignore_index=True).drop_duplicates("event_id", keep="last")
    HIST.mkdir(parents=True, exist_ok=True)
    allx.to_parquet(FORECASTS, index=False)
    return allx


def _weather(r) -> dict | None:
    """A game's kickoff conditions for the site: {"in": 1} indoors; otherwise temperature (F), wind (mph), chances of
    rain and snow, and where they came from ("o" observed, "f" forecast). Normals aren't shown."""
    src = getattr(r, "wx_source", None)
    if src == "indoor":
        return {"in": 1}
    ot = getattr(r, "wxo_temp", np.nan)
    if ot == ot and ot is not None:        # a finished game shows what the station recorded
        return {"t": int(round(ot)), "w": int(round(r.wxo_wind)) if np.isfinite(r.wxo_wind) else None,
                "r": round(float(r.wxo_rain), 2), "s": round(float(r.wxo_snow), 2), "src": "o"}
    if src != "forecast" or not np.isfinite(getattr(r, "wx_temp", np.nan)):
        return None
    return {"t": int(round(r.wx_temp)), "w": int(round(r.wx_wind)) if np.isfinite(r.wx_wind) else None,
            "r": round(float(r.wx_rain), 2), "s": round(float(r.wx_snow), 2), "src": "f"}


def publish(st: dict):
    S, G, up, T, M, meta, sigma = st["S_now"], st["G"], st["up"], st["T"], st["M"], st["meta"], st["sigma"]
    now = dt.datetime.now(dt.timezone.utc)
    TM = team_meta(G, st["events"])
    TEAMS = [t for t in st["teams"] if t in TM]
    key = {t: TM[t]["team"] for t in TEAMS}          # ESPN id -> nickname (NFL) or school (college): the site's key
    wk_now = st["wk_now"]
    # Power is measured against an average NFL team, or an average FBS team in college
    REF = [t for t in TEAMS if TM[t].get("conf") == "FBS"] if COLLEGE else TEAMS
    ref_i = np.array([TEAMS.index(t) for t in REF])

    # ---------------------------------------------------------------- current power
    states = team_states(st["snap_now"], st["finals"], S, st["elo_now"], st["kal"], st["starters"], wk_now, TEAMS,
                         st.get("talent"), st.get("roster_now"), st.get("form"))
    MM = margin_matrices(M, meta, states, S, min(wk_now, regular_weeks(S)), TEAMS)
    is_ref = np.isin(np.arange(len(TEAMS)), ref_i)
    power = (MM["reg_neutral"][:, ref_i].sum(1)) / (len(REF) - is_ref)
    P = dict(zip(TEAMS, power))
    hfa = float(np.mean(MM["reg_home"][np.ix_(ref_i, ref_i)] - MM["reg_neutral"][np.ix_(ref_i, ref_i)]))

    # power at the start of every week this season (each team's pre-game inputs that week)
    cur = T[(T["season"] == S)].sort_values("date")
    hist_rows = []
    last_state: dict[str, dict] = {}
    feat_cols = [c for c in TEAM_FEATS if c != "locked"]      # the same inputs as today's power
    for wk in sorted(cur["wk"].unique()):
        if wk > wk_now:
            break
        g = cur[cur["wk"] == wk]
        for side in ("a", "b"):
            for r in g.itertuples():
                t = getattr(r, f"{side}_team")
                last_state[t] = {c: getattr(r, f"{side}_{c}") for c in feat_cols}
        if not all(t in last_state for t in TEAMS):
            continue
        stw = pd.DataFrame([{"team": t, **v, "rest": 7.0, "travel": 0.0} for t, v in last_state.items()])
        pairs = [(a, b) for a in TEAMS for b in REF if a != b]
        tt = pair_table(stw, pairs, 0.0, 0, wk)
        m = blend_predict(M, meta, tt)
        pw = pd.Series(m).groupby([a for a, _ in pairs]).mean()
        for t, v in pw.items():
            hist_rows.append({"wk": int(wk), "team": t, "power": float(v)})
    for t in TEAMS:
        hist_rows.append({"wk": int(wk_now) if wk_now <= regular_weeks(S) + 4 else regular_weeks(S) + 5, "team": t, "power": float(P[t]), "now": True})
    PH = pd.DataFrame(hist_rows).drop_duplicates(["wk", "team"], keep="last")

    # ---------------------------------------------------------------- forecasts
    upT = T[T["margin"].isna() & (T["season"] == S)].copy()
    doneT = T[T["margin"].notna() & (T["season"] == S)].copy()

    def fc(Mx, t):
        if not len(t):
            return t.assign(pred=[], total_pred=[])
        t = t.copy()
        t["pred"] = blend_predict(Mx, meta, t)
        t["total_pred"] = Mx["total"].predict(t)
        return t
    # last regular-season week: a team with its seed settled may rest starters. The linear model's lock input prices
    # it; this re-checks after every result, so a Saturday result can lock a team that plays Sunday (playoffs.rest_flags)
    rest = {}
    if not COLLEGE:
        reg_s = G[(G["season"] == S) & (G["stype"] == 2)]
        rest = playoffs.rest_flags(reg_s.assign(margin=reg_s["home_pts"] - reg_s["away_pts"]),
                                   up[(up["season"] == S) & (up["stype"] == 2)], S, regular_weeks(S))
    if rest and len(upT) and "a_locked" in upT:
        for c in ("a", "b"):
            upT[f"{c}_locked"] = np.where((upT["stype"] == 2) & upT[f"{c}_team"].isin(list(rest)), 1.0, 0.0)
    lin = M["linear"]
    lock_pts = (1 - meta["w_net"]) * float(dict(zip(lin.names(), lin.coef)).get("d_locked", 0.0))
    upT = _mix_questionable(M, meta, fc(M, upT), st["starters"])
    doneT = fc(st["M_ahead"], doneT)
    # the market-aware total (edge.market_total): the total line moved b of the way toward ours
    b_tot = _edge_total_b()
    for x in (upT, doneT):
        if len(x):
            x["total_mkt"] = edge.market_total(x["total_line"].astype(float), x["total_pred"], b_tot) if b_tot is not None else np.nan
    pre = upT[pregame_rows(upT, now)] if len(upT) else upT
    if len(pre):
        # the projected starters go with each stored forecast, so "who starts" can be graded once games are played
        # so do the weather inputs it was priced with (the forecast, or the venue's normals)
        wx = [c for c in ("wx_source", "wx_temp", "wx_wind", "wx_rain", "wx_snow") if c in pre]
        mk = [c for c in ("total_line", "total_mkt") if c in pre]    # the line and the market-aware total at lock
        rows = pre[["event_id", "pred", "total_pred", "a_qb_id", "b_qb_id", "p_qb_a", "p_qb_b"] + wx + mk].rename(
            columns={"a_qb_id": "qb_home", "b_qb_id": "qb_away", "p_qb_a": "p_qb_home", "p_qb_b": "p_qb_away"}
        ).assign(made=now.isoformat(), src="live")
        stored = store_forecasts(rows)
    else:
        stored = pd.read_parquet(FORECASTS) if FORECASTS.exists() else pd.DataFrame(columns=["event_id"])
    # a finished game uses the forecast stored before kickoff when one exists
    if len(stored) and len(doneT):
        sm = stored.set_index("event_id")
        kick = pd.to_datetime(doneT["date"], utc=True)
        made = pd.to_datetime(doneT["event_id"].map(sm["made"]) if "made" in sm else None, utc=True, errors="coerce")
        use = doneT["event_id"].isin(sm.index) & (made < kick)
        doneT.loc[use, "pred"] = doneT.loc[use, "event_id"].map(sm["pred"])
        doneT.loc[use, "total_pred"] = doneT.loc[use, "event_id"].map(sm["total_pred"])
        if "total_mkt" in sm:       # forecasts stored before the market-aware total have none
            has = use & doneT["event_id"].map(sm["total_mkt"]).notna()
            doneT.loc[has, "total_mkt"] = doneT.loc[has, "event_id"].map(sm["total_mkt"])
        doneT["src"] = np.where(use, "stored", "season-ahead")
    else:
        doneT["src"] = "season-ahead"

    names = st["qg"].groupby("passer_id")["name"].last().to_dict()
    full = _full_names(st)

    def game_row(r, done: bool):
        p = model.win_prob(r.pred, sigma)
        tp = r.total_pred
        ph, pa = (tp + r.pred) / 2, (tp - r.pred) / 2
        d = {"id": r.event_id, "date": r.date, "wk": int(r.wk), "label": week_label(S, int(r.wk)), "stype": int(r.stype),
             "home": key.get(r.home_id), "away": key.get(r.away_id), "neutral": bool(r.neutral), "venue": r.venue,
             "city": r.city, "p_home": _r(p, 4), "margin": _r(r.pred, 2), "total": _r(tp, 1), "pts_home": _r(ph, 1),
             "pts_away": _r(pa, 1), "line": _r(r.home_line, 1), "total_line": _r(r.total_line, 1),
             "total_mkt": _r(getattr(r, "total_mkt", np.nan), 1),
             "qb_home": full.get(r.a_qb_id) or names.get(r.a_qb_id), "qb_away": full.get(r.b_qb_id) or names.get(r.b_qb_id),
             "qb_home_delta": _r(r.a_qb_delta, 3), "qb_away_delta": _r(r.b_qb_delta, 3)}
        if not done and r.stype == 2:
            for t, k in ((r.home_id, "home"), (r.away_id, "away")):
                if t in rest:
                    d[f"settled_{k}"] = int(rest[t])
        for side, k in (("a", "home"), ("b", "away")):
            pq = getattr(r, f"p_qb_{side}", 1.0)
            if not done and pq == pq and pq < 1:
                alt = st["starters"].get(getattr(r, f"{side}_team"), {})
                d[f"qb_{k}_p"] = _r(pq, 3)
                d[f"qb_{k}_alt"] = full.get(alt.get("alt_id")) or alt.get("alt_name")
        wx = _weather(r)
        if wx:
            d["wx"] = wx
        note = getattr(r, "note", None)
        if COLLEGE and isinstance(note, str) and note:
            d["note"] = note
        if r.line_provider if hasattr(r, "line_provider") else False:
            d["book"] = r.line_provider
        if done:
            d.update({"home_pts": int(r.home_pts), "away_pts": int(r.away_pts), "src": r.src, "ot": bool(getattr(r, "ot", False))})
        return d
    upcoming = [game_row(r, False) for r in upT.sort_values("date").itertuples()]
    # when each upcoming game's stored forecast was made: the live watch runs a refresh shortly before kickoff when
    # it's older than that (live.pregame_due)
    made = stored.set_index("event_id")["made"].to_dict() if len(stored) and "made" in stored else {}
    for d in upcoming:
        if made.get(d["id"]):
            d["made"] = str(made[d["id"]])
    results = [game_row(r, True) for r in doneT.sort_values("date").itertuples()]
    # this season's record of the forecasts
    summ = {}
    if len(doneT):
        y = model.outcome(doneT["margin"])
        pp = model.prob(doneT["pred"], sigma)
        summ = {"n": int(len(doneT)), "log_loss": float(model.log_loss(y, pp).mean()),
                "accuracy": float(((pp > 0.5) == (y > 0.5))[y != 0.5].mean()),
                "mae": float(np.abs(doneT["pred"] - doneT["margin"]).mean())}
        ln = doneT[doneT["home_line"].notna()]
        if len(ln):
            yl = model.outcome(ln["margin"])
            bts = json.loads((ARTIFACTS / "backtest.json").read_text())
            pl = model.prob(-ln["home_line"], bts.get("line_sigma", 13.0))
            summ["lines"] = {"n": int(len(ln)), "model": float(model.log_loss(yl, model.prob(ln["pred"], sigma)).mean()),
                             "line": float(model.log_loss(yl, pl).mean()),
                             "ats": float((np.sign(ln["pred"] + ln["home_line"]) == np.sign(ln["margin"] + ln["home_line"]))[
                                 (ln["margin"] + ln["home_line"]) != 0].mean())}
    write("games.json", {"season": S, "wk_now": wk_now, "label": week_label(S, wk_now), "sigma": sigma,
                         "rest_shift": round(lock_pts, 1) if rest else None, "upcoming": upcoming, "results": results, "summary": summ})
    try:        # research data only: a failure here shouldn't stop the site's publish
        write("parts.json", forecast_parts(M, upT, meta["w_net"], now))
    except Exception as e:
        log(f"  parts.json skipped: {e!r}")

    # ---------------------------------------------------------------- playoffs
    I = {t: i for i, t in enumerate(TEAMS)}
    # injured regular starters: margins with and without them, and their chance of being back by any date
    back = {} if COLLEGE else _returns(st, G, up, S, TEAMS)
    back_p: dict[str, dict] = {}
    MMq = {(False, False): MM}
    if back:
        reg = states.copy()
        for t in back:
            q = st["starters"][t]
            reg.loc[reg["team"] == t, ["qb_val", "qb_delta"]] = [q["reg_val"], q["reg_delta"]]
        wk_m = min(wk_now, regular_weeks(S))
        MMq[(True, True)] = margin_matrices(M, meta, reg, S, wk_m, TEAMS)
        MMq[(True, False)] = margin_matrices(M, meta, reg, S, wk_m, TEAMS, states_b=states)
        MMq[(False, True)] = margin_matrices(M, meta, states, S, wk_m, TEAMS, states_b=reg)

    def margin_fn(h, a, neutral, playoff, qh=False, qa=False):
        X = MMq[(bool(qh), bool(qa))]
        if playoff:
            return X["post_neutral" if neutral else "post_home"][I[h], I[a]]
        return X["reg_neutral" if neutral else "reg_home"][I[h], I[a]] + lock_pts * ((h in rest) - (a in rest))
    n_sims = 10000 if st.get("mode") != "fast" else 2000
    if COLLEGE:
        sim, ranks = _cfp(st, TEAMS, TM, P, states, margin_fn, sigma, n_sims)
    else:
        ranks = {}
        reg = G[(G["season"] == S) & (G["stype"] == 2)]
        rem = up[(up["season"] == S) & (up["stype"] == 2)]
        done_reg = reg.assign(margin=reg["home_pts"] - reg["away_pts"])
        tau = {t: float(np.clip(0.8 * s, 1.5, 4.5)) for t, s in zip(states["team"], states["kal_sd"])}
        official, played_post = None, {}
        if not len(rem) and len(reg):
            official = _official_seeds(S)
            post = G[(G["season"] == S) & (G["stype"] == 3)]
            for r in post.itertuples():
                if r.home_id in I and r.away_id in I:
                    played_post[frozenset((I[r.home_id], I[r.away_id]))] = I[r.home_id] if r.home_pts > r.away_pts else I[r.away_id]
        sim = playoffs.simulate(done_reg, rem, margin_fn, sigma, tau, S, n_sims=n_sims, official_seeds=official,
                                played_post=played_post, back=back)
        sim["official"] = official
        # each injured regular's chance of being back for the team's next game and for the wild-card round
        wc = playoffs.round_dates(done_reg, rem)[0]
        for t, f in back.items():
            nxt = up[(up["season"] == S) & ((up["home_id"] == t) | (up["away_id"] == t))]
            d = pd.to_datetime(nxt["date"], utc=True).min() if len(nxt) else None
            back_p[t] = {"next": f(d) if d is not None else None, "playoffs": f(wc)}
    sim_by = {t["id"]: t for t in sim["teams"]}

    # ---------------------------------------------------------------- styles
    sty = _styles(st, key)

    # ---------------------------------------------------------------- ratings table
    games_cur = G[G["season"] == S]
    sos = {}
    for t in TEAMS:
        g = games_cur[(games_cur["home_id"] == t) | (games_cur["away_id"] == t)]
        opp = np.where(g["home_id"] == t, g["away_id"], g["home_id"])
        sos[t] = float(np.mean([P[o] for o in opp])) if len(opp) else None
    sn = st["snap_now"].set_index("team")
    fi = st["finals"][st["finals"]["season"] == S - 1].set_index("team")
    mu = st["lg_mu"]
    last_wk = PH[~PH.get("now", pd.Series(False, index=PH.index)).fillna(False).astype(bool)]
    prev_power = last_wk.sort_values("wk").groupby("team")["power"].last().to_dict() if len(last_wk) else {}
    # last week's Power rank, for the rank moves beside each rank (same as hoop2vec's rank_prev, which is since yesterday)
    prev_rank = {t: i for i, t in enumerate(sorted((t for t in prev_power if t in TEAMS), key=lambda t: -prev_power[t]), 1)}

    def blended(t, c):
        gp = sn.loc[t, "gp"] if t in sn.index else 0
        g = min(gp / 12, 1)
        cur_v = sn.loc[t, c] if t in sn.index else 0.0
        pri = fi.loc[t, c] if t in fi.index else 0.0
        return float(cur_v + (1 - g) * 0.6 * pri)
    rows = []
    order = sorted(TEAMS, key=lambda t: -P[t])
    for rank, t in enumerate(order, 1):
        m = TM.get(t, {"team": t})
        w, l, ti = _record(G[G["season"] == S], t)
        stq = st["starters"].get(t, {})
        so = sty["current"].get(t, {})
        sm = sim_by.get(t, {})
        rows.append({"rank": rank, "team": key[t], "slug": slug(key[t]), "id": t, "abbr": m.get("abbr"), "name": m.get("name"),
                     "logo": m.get("logo"), "color": m.get("color"), "alt_color": m.get("alt"), "conf": m.get("conf"), "div": m.get("div"),
                     "w": w, "l": l, "t": ti, "power": _r(P[t], 2), "trend": _r(P[t] - prev_power[t], 2) if t in prev_power else None,
                     "rank_prev": prev_rank.get(t),
                     "off": _r(mu + blended(t, "pts_o"), 1), "def": _r(mu + blended(t, "pts_d"), 1),
                     "epa_o": _r(blended(t, "epa_o"), 3), "epa_d": _r(blended(t, "epa_d"), 3),
                     "pass_o": _r(blended(t, "pass_o"), 3), "pass_d": _r(blended(t, "pass_d"), 3),
                     "rush_o": _r(blended(t, "rush_o"), 3), "rush_d": _r(blended(t, "rush_d"), 3),
                     "sr_o": _r(blended(t, "sr_o"), 3), "sr_d": _r(blended(t, "sr_d"), 3),
                     "elo": _r(st["elo_now"].get(t), 0), "kal": _r(states.set_index("team").loc[t, "kal"], 2),
                     "sos": _r(sos[t], 2),
                     "qb": full.get(stq.get("qb_id")) or stq.get("qb_name"), "qb_id": stq.get("qb_id"),
                     "qb_val": _r(stq.get("qb_val"), 3), "qb_delta": _r(stq.get("qb_delta"), 3),
                     "qb_pts": _r(_qb_points(M, meta, states, t, stq, REF), 2),
                     "qb_changed": stq.get("changed"), "qb_usual": full.get(stq.get("usual_id")) or stq.get("usual_name"),
                     **({"qb_p": _r(1 - stq["p_alt"], 3), "qb_status": stq.get("qb_status"),
                         "qb_alt": full.get(stq["alt_id"]) or stq.get("alt_name"), "qb_alt_status": stq.get("alt_status")}
                        if stq.get("p_alt") else {}),
                     "qb_usual_status": stq.get("usual_status"),
                     **({"qb_reg": full.get(stq["reg_id"]) or stq.get("reg_name"), "qb_reg_status": stq.get("reg_status"),
                         "qb_reg_next": _r(back_p[t]["next"], 3), "qb_reg_po": _r(back_p[t]["playoffs"], 3)}
                        if t in back_p else {}),
                     "off_arch": so.get("offense_arch"), "def_arch": so.get("defense_arch"),
                     "proj_w": _r(sm.get("proj_w"), 1), "p_playoffs": _r(sm.get("p_playoffs"), 4), "p_div": _r(sm.get("p_div"), 4),
                     "p_bye": _r(sm.get("p_bye"), 4), "p_sb": _r(sm.get("p_r_sb", sm.get("p_final")), 4),
                     "p_champ": _r(sm.get("p_champ"), 4), **({"p_playoffs": _r(sm.get("p_cfp"), 4), "p_div": _r(sm.get("p_conf"), 4),
                                                              "rank_cfp": ranks.get("cfp", {}).get(t), "rank_ap": ranks.get("ap", {}).get(t)}
                                                            if COLLEGE else {})})
    updated = now.strftime("%Y-%m-%d %H:%M UTC")
    write("ratings.json", {"updated": updated, "season": S, "wk_now": wk_now, "label": week_label(S, wk_now),
                           "hfa": _r(hfa, 2), "mu": _r(mu, 2), "teams": rows})
    write("power_history.json", {"season": S, "teams": {key[t]: [[int(r.wk), _r(r.power, 2)] for r in d.sort_values("wk").itertuples()]
                                                       for t, d in PH.groupby("team")}})

    # ---------------------------------------------------------------- playoffs.json
    if COLLEGE:
        pteams = []
        for t in sim["teams"]:
            w, l, ti = _record(G[G["season"] == S], t["id"])
            pteams.append({**{k: (_r(v, 4) if isinstance(v, float) else v) for k, v in t.items() if k not in ("id",)},
                           "team": key[t["id"]], "w": w, "l": l, "t": ti, "power": _r(P[t["id"]], 2),
                           "rank_cfp": ranks.get("cfp", {}).get(t["id"]), "rank_ap": ranks.get("ap", {}).get(t["id"])})
        write("playoffs.json", {"season": S, "format": "cfp", "n_sims": sim["n_sims"], "n_seeds": 12, "official": bool(sim.get("official")),
                                "loss_pts": sim["loss_pts"], "ranking": ranks.get("title"),
                                "today": [key[t] for t in sim["today"]], "leaders": {c: key[t] for c, t in sim["leaders"].items()},
                                "teams": pteams, "post": _post_games(G, up, S, key)})
    else:
        pteams = []
        for t in sim["teams"]:
            w, l, ti = _record(G[G["season"] == S], t["id"])
            pteams.append({**{k: (_r(v, 4) if isinstance(v, float) else v) for k, v in t.items() if k not in ("id",)},
                           "team": key[t["id"]], "w": w, "l": l, "t": ti, "power": _r(P[t["id"]], 2)})
        write("playoffs.json", {"season": S, "n_sims": sim["n_sims"], "n_seeds": sim["n_seeds"], "official": bool(sim["official"]),
                                "today": {c: [key[t] for t in lst] for c, lst in (sim["official"] or sim["standings_seeds"]).items()},
                                "divisions": {d: [key[t] for t in ts] for d, ts in playoffs.DIVISIONS.items()},
                                "teams": pteams, "post": _post_games(G, up, S, key)})

    # ---------------------------------------------------------------- players
    pl = _players(st, key, TM)
    # ---------------------------------------------------------------- teams
    _teams(st, key, TM, rows, results, upcoming, PH, pl, sty)
    # ---------------------------------------------------------------- college: NFL draft prospects
    if COLLEGE and (st.get("mode") != "live" or not (SITE_DATA / "prospects.json").exists()):   # daily is often enough
        from . import prospects
        try:
            prospects.publish(st, write, key, retrain=st.get("mode") in ("train", "backtest", "all"))
            log("  prospects written")
        except Exception as e:   # the board is extra: a failure here shouldn't stop the ratings from publishing
            log(f"  prospects skipped: {e!r}")
    # ---------------------------------------------------------------- matchups: model + team vectors
    lin = M["linear"]
    # every linear input, by name: the Matchups page fills in talent and roster value from the team vectors, and
    # gives its made-up games zero for weather and the final-week lock
    write("model.json", {"lin": {"names": lin.names(), "coef": [round(float(c), 6) for c in lin.coef]},
                         "net": M["net"].export(), "net_feats": model.NET_FEATS, "w_net": meta["w_net"], "sigma": sigma,
                         "g_div": 12.0, "wk_now": min(wk_now, regular_weeks(S)), "post_wk": regular_weeks(S) + (1 if COLLEGE else 2),
                         "sb_wk": regular_weeks(S) + 4,
                         "total": M["total"].export(),
                         "lg_total": float(T[T["season"] == S]["lg_total"].iloc[0]) if (T["season"] == S).any() else 44.0})
    vec = {key[r["team"]]: {k: _r(v, 5) for k, v in r.items() if k != "team"} for r in states.to_dict("records") if r["team"] in key}
    from . import geo
    write("vectors.json", {"teams": vec, "loc": {key[t]: geo.home_loc(t, S) for t in TEAMS}})
    # ---------------------------------------------------------------- backtest, meta
    bt = json.loads((ARTIFACTS / "backtest.json").read_text())
    abl = ARTIFACTS / "ablation.json"
    if abl.exists():
        bt["ablation"] = json.loads(abl.read_text())
    write("backtest.json", bt)
    inj = [{"team": key.get(i["team_id"]), "player": i["name"], "pos": i["pos"], "status": i["status"], "detail": i["detail"]}
           for i in st["inj"] if i.get("team_id") in key]
    write("meta.json", {"updated": updated, "season": S, "wk_now": wk_now, "label": week_label(S, wk_now),
                        "n_games_train": meta.get("n_train"), "w_net": meta["w_net"], "sigma": sigma, "hfa": _r(hfa, 2),
                        "mu": _r(mu, 2), "first_season": int(G["season"].min()), "injuries": inj,
                        "n_games": int(len(G)), "n_plays": int(st["P"]["epa"].notna().sum())})
    # written last: an open page that sees a new stamp reloads all of its data, so it never mixes two versions
    write("version.json", {"updated": updated})
    log(f"  site data written to {SITE_DATA}")
    from . import site
    site.write()


# ------------------------------------------------------------------ helpers
def _mix_questionable(M, meta, t: pd.DataFrame, starters: dict) -> pd.DataFrame:
    """Each team's next game, when the call on its starter hangs on a Questionable listing (``p_alt`` in
    pipeline.project_starters): the margin is the average of the two quarterbacks' margins, weighted by their chances
    to start. With both teams in that spot the two shifts add. ``p_qb_a`` / ``p_qb_b``: the shown starter's chance."""
    t = t.copy()
    t["p_qb_a"], t["p_qb_b"] = 1.0, 1.0
    if not len(t):
        return t
    nxt: dict[str, tuple] = {}
    for r in t.sort_values("date").itertuples():
        for side in ("a", "b"):
            nxt.setdefault(getattr(r, f"{side}_team"), (r.Index, side))
    shift = pd.Series(0.0, index=t.index)
    for team, (i, side) in nxt.items():
        q = starters.get(team, {})
        if not q.get("p_alt"):
            continue
        alt = t.loc[[i]].copy()
        alt[f"{side}_qb_val"], alt[f"{side}_qb_delta"], alt[f"{side}_qb_new"] = q["alt_val"], q["alt_delta"], q["alt_new"]
        shift[i] += q["p_alt"] * (float(blend_predict(M, meta, alt)[0]) - t.at[i, "pred"])
        t.at[i, f"p_qb_{side}"] = 1 - q["p_alt"]
    t["pred"] = t["pred"] + shift
    return t


def _full_names(st) -> dict:
    """Athlete id -> full display name from box scores."""
    box = st.get("_box")
    if box is None:
        from .parse import load
        box = load("players", [st["S_now"] - 1, st["S_now"]])
        st["_box"] = box
    return box.drop_duplicates("athlete_id", keep="last").set_index("athlete_id")["name"].to_dict()


def _qb_points(M, meta, states, team, stq, ref) -> float:
    """What the expected starter is worth vs the team's recent starters, in points against an average opponent."""
    if not stq or abs(stq.get("qb_delta", 0)) < 1e-9:
        return 0.0
    s = states.copy()
    alt = s.copy()
    alt.loc[alt["team"] == team, ["qb_val", "qb_delta", "qb_new"]] = [stq["qb_base"], 0.0, stq["base_new"]]
    opp = [t for t in ref if t != team]
    pairs = [(team, o) for o in opp]
    a = blend_predict(M, meta, pair_table(s, pairs, 0.0, 0, 10)).mean()
    b = blend_predict(M, meta, pair_table(alt, pairs, 0.0, 0, 10)).mean()
    return float(a - b)


def _returns(st, G, up, S, teams) -> dict:
    """Team -> f(date): the chance its injured regular starter is back by then. Weeks count from the first missed
    game; the starter is known to be out through the latest missed game, through the next game when a report names the fill-in
    as the starter, and for the season when a report calls it season-ending. Listed Questionable, the starter is back for the
    next game with the same odds the game forecast uses (qb.p_questionable), and the curve takes over after."""
    curve = st.get("qb_return")
    if curve is None:
        return {}
    out = {}
    for t in teams:
        q = st["starters"].get(t, {})
        m = q.get("reg_missed", 0)
        g = G[(G["season"] == S) & ((G["home_id"] == t) | (G["away_id"] == t)) & G["home_pts"].notna()]
        if not q.get("reg_id") or m < 1 or len(g) < m or q.get("reg_done"):
            continue
        dates = pd.to_datetime(g["date"], utc=True).sort_values()
        first, last = dates.iloc[-m], dates.iloc[-1]
        k_out = round((last - first).days / 7)
        nxt = up[(up["season"] == S) & ((up["home_id"] == t) | (up["away_id"] == t))]
        nd = pd.to_datetime(nxt["date"], utc=True).min() if len(nxt) else None
        locked = nd if q.get("named") else None
        q_odds = q.get("p_alt") if (q.get("alt_id") == q["reg_id"] and nd is not None and locked is None) else None

        def f(d, first=first, k_out=k_out, ir=bool(q.get("reg_ir")), locked=locked, nd=nd, q_odds=q_odds):
            d = pd.Timestamp(d)
            d = d.tz_localize("UTC") if d.tzinfo is None else d
            if locked is not None and d <= locked:
                return 0.0
            k = max(1, round((d - first).days / 7))
            if q_odds is not None:
                if d <= nd:                   # the team plays no game before its next one
                    return float(q_odds)
                k_nd = max(1, round((nd - first).days / 7))
                return float(q_odds + (1 - q_odds) * qb.p_back(curve, max(k_out, k_nd), k, ir))
            return qb.p_back(curve, k_out, k, ir)
        out[t] = f
    return out


def _official_seeds(season: int):
    try:
        from .http import get_json
        d = get_json(f"https://site.api.espn.com/apis/v2/sports/football/nfl/standings?season={season}")
    except Exception:
        return None
    out = {}
    for conf in d.get("children", []):
        name = conf.get("abbreviation") or conf.get("name", "")[:3]
        rows = []
        for e in (conf.get("standings") or {}).get("entries", []):
            sd = {s.get("name"): s.get("value") for s in e.get("stats", [])}
            if sd.get("playoffSeed"):
                rows.append((sd["playoffSeed"], str(e["team"]["id"])))
        n = 7 if season >= 2020 else 6
        rows = [r for r in sorted(rows) if r[0] <= n]
        if len(rows) == n:
            out["AFC" if "A" in name[:1] else "NFC"] = [playoffs.IDX[t] for _, t in rows if t in playoffs.IDX]
    return out if len(out) == 2 else None


def _post_games(G, up, S, key):
    """Postseason games this season (college: the CFP only; bowls are on the Games page)."""
    out = []
    for df, done in ((G, True), (up, False)):
        p = df[(df["season"] == S) & (df["stype"] == 3)]
        if COLLEGE:
            p = p[p["round"].astype(str).str.startswith("CFP")]
        for r in p.sort_values("date").itertuples():
            out.append({"round": r.round, "home": key.get(r.home_id), "away": key.get(r.away_id), "date": r.date,
                        "home_pts": int(r.home_pts) if done else None, "away_pts": int(r.away_pts) if done else None,
                        **({"note": r.note} if COLLEGE and isinstance(getattr(r, "note", None), str) else {})})
    return out


def _rankings(S: int, refresh: bool) -> dict:
    """ESPN's current CFP committee and AP top 25 (team id -> rank), when they are for this season."""
    from .http import cached_json
    try:
        d = cached_json(f"https://site.api.espn.com/apis/site/v2/sports/football/{ESPN_SLUG}/rankings",
                        espn.RAW / "rankings.json.gz", refresh=refresh)
    except Exception as e:
        print(f"  rankings: {e}")
        return {}
    out = {}
    for r in d.get("rankings", []):
        typ = {"cfp": "cfp", "ap": "ap"}.get(r.get("type"))
        yr = (r.get("season") or {}).get("year")
        if not typ or (yr and int(yr) != S) or (not yr and str(S) not in str(r.get("headline", ""))):
            continue
        out[typ] = {str(x["team"]["id"]): int(x["current"]) for x in r.get("ranks", []) if x.get("team")}
        if typ == "cfp":
            out["title"] = r.get("shortHeadline") or r.get("headline")
    return out


def _cfp(st, TEAMS, TM, P, states, margin_fn, sigma, n_sims):
    """College Football Playoff odds (cfp.py) from this season's games, title-game slots and the committee ranking."""
    S, G, up = st["S_now"], st["G"], st["up"]
    fbs = [t for t in TEAMS if TM[t].get("conf") == "FBS"]
    conf = {t: TM[t].get("div") for t in TEAMS}
    confs = sorted({conf[t] for t in fbs if conf[t] and conf[t] != "Independent"})
    fcs_po = lambda df: df["note"].astype(str).str.contains("FCS Championship", na=False)  # noqa: E731

    def ccg_of(df):
        c = [cfp.ccg_conf(n, confs) if isinstance(n, str) else None for n in df["note"]]
        ok = [cc is not None and conf.get(h) == cc and conf.get(a) == cc for cc, h, a in zip(c, df["home_id"], df["away_id"])]
        return pd.Series(c, index=df.index), pd.Series(ok, index=df.index)
    reg = G[(G["season"] == S) & (G["stype"] == 2)]
    reg = reg[~fcs_po(reg)]
    rc, rok = ccg_of(reg)
    ccgs: dict[str, dict] = {}
    for r, c in zip(reg[rok].itertuples(), rc[rok]):
        ccgs[c] = {"winner": r.home_id if r.home_pts > r.away_pts else r.away_id, "teams": [r.home_id, r.away_id]}
    done = reg[~rok].assign(margin=lambda d: d["home_pts"] - d["away_pts"])
    rem = up[(up["season"] == S) & (up["stype"] == 2)]
    rem = rem[~fcs_po(rem)]
    uc, uok = ccg_of(rem)
    rem = rem[~uok]
    # title-game slots from the schedule, TBD ones included
    for e in st["events"].get(S, []):
        c = cfp.ccg_conf(e.get("note"), confs) if e.get("stype") == 2 else None
        if not c or e.get("completed") or c in ccgs:
            continue
        tms = [t for t in (e["home_id"], e["away_id"]) if t in TM and conf.get(t) == c]
        ccgs[c] = {"teams": tms, "neutral": bool(e.get("neutral")),
                   "host": e["home_id"] if not e.get("neutral") and e["home_id"] in tms else None}
    # conferences that played a title game last season are assumed to play one this season until ESPN lists it
    prev = G[(G["season"] == S - 1) & (G["stype"] == 2)]
    for n in prev["note"].dropna():
        c = cfp.ccg_conf(n, confs)
        if c and c not in ccgs:
            ccgs[c] = {"teams": [], "neutral": True}
    ranks = _rankings(S, refresh=st.get("mode") != "publish")
    ranking = [t for t, _ in sorted(ranks.get("cfp", {}).items(), key=lambda x: x[1])]
    losses = {}
    for t in fbs:
        g = G[(G["season"] == S) & ((G["home_id"] == t) | (G["away_id"] == t))]
        m = np.where(g["home_id"] == t, g["home_pts"] - g["away_pts"], g["away_pts"] - g["home_pts"])
        losses[t] = float((m < 0).sum())
    loss_pts = cfp.fit_loss_pts({t: P[t] for t in fbs}, losses, ranking)
    idx = {t: i for i, t in enumerate(TEAMS)}
    post = pd.concat([G[(G["season"] == S) & (G["stype"] == 3)], up[(up["season"] == S) & (up["stype"] == 3)]], ignore_index=True)
    official = cfp.official_bracket(post, ranking, idx) if len(post) else None
    played = {}
    for r in G[(G["season"] == S) & (G["stype"] == 3) & G["round"].astype(str).str.startswith("CFP")].itertuples():
        if r.home_id in idx and r.away_id in idx:
            played[frozenset((idx[r.home_id], idx[r.away_id]))] = idx[r.home_id] if r.home_pts > r.away_pts else idx[r.away_id]
    # how far a team's true strength can be from its rating: the margin rating's own sd. With 0.8 of it, as in the NFL, simulated
    # win totals came out too narrow (research/college_settings.md).
    tau = {t: float(np.clip(s, 2.0, 7.0)) for t, s in zip(states["team"], states["kal_sd"])}
    sim = cfp.simulate(TEAMS, fbs, conf, done, rem, ccgs, margin_fn, sigma, tau, P, loss_pts, n_sims=n_sims,
                       official=official, played_post=played)
    sim["official"] = official
    log(f"  CFP odds: {len(rem)} games left, title games {sorted(ccgs)}, {loss_pts:g} points per loss")
    return sim, ranks


def _styles(st, key) -> dict:
    p = st["P"]
    ts = style.team_season(p)
    z = style.standardize(ts)
    mfile = style.STYLE_DIR / "style_model.json"
    m = json.loads(mfile.read_text()) if mfile.exists() and st.get("mode") not in ("train", "all") else style.fit(z)
    sc = style.scores(z, m)
    nm = style.names()
    for blk in ("offense", "defense"):
        for k, d in enumerate(nm.get(blk, {}).get("dims", [])):
            if d.get("flip"):
                sc[f"{blk}_f{k}"] = -sc[f"{blk}_f{k}"]
    seasons = {}
    raw = ts.set_index(["season", "team"])
    zz = z.set_index(["season", "team"])
    for s, d in sc.groupby("season"):
        rows = []
        for r in d.itertuples():
            if r.team not in key:
                continue
            row = {"team": key[r.team], "off": [_r(getattr(r, f"offense_f{k}"), 2) for k in range(style.N_FACT)],
                   "def": [_r(getattr(r, f"defense_f{k}"), 2) for k in range(style.N_FACT)],
                   "oa": int(r.offense_arch), "da": int(r.defense_arch)}
            if s == st["S_now"] or s == st["S_now"] - 1:
                row["raw"] = {c: _r(raw.loc[(s, r.team), c], 4) for c in raw.columns if c.endswith(tuple(style.OFF) + tuple(style.DEF)) and (s, r.team) in raw.index}
                row["z"] = {c: _r(zz.loc[(s, r.team), c], 2) for c in zz.columns if (s, r.team) in zz.index}
            rows.append(row)
        seasons[int(s)] = rows
    loadings = {blk: {"features": [c.split(":")[1] for c in mm["features"]], "loadings": mm["loadings"]} for blk, mm in m.items()}
    for blk in loadings:
        for k, d in enumerate(nm.get(blk, {}).get("dims", [])):
            if d.get("flip"):
                loadings[blk]["loadings"][k] = [-x for x in loadings[blk]["loadings"][k]]
    write("style.json", {"names": nm, "labels": {"offense": style.OFF, "defense": style.DEF}, "loadings": loadings,
                         "seasons": seasons, "current": st["S_now"]})
    cur = {}
    for r in sc[sc["season"] == st["S_now"]].itertuples():
        cur[r.team] = {"offense_arch": int(r.offense_arch), "defense_arch": int(r.defense_arch)}
    return {"current": cur, "table": sc}


POS_GROUP = {"QB": "QB", "RB": "RB", "FB": "RB", "WR": "WR", "TE": "TE", "K": "K", "PK": "K", "P": "P",
             "OT": "OL", "G": "OL", "C": "OL", "OL": "OL", "T": "OL", "OG": "OL"}


def _wpa(st, box: pd.DataFrame) -> pd.DataFrame | None:
    """Every player's win probability added (wpa.table): season, athlete_id, team_id, name, grp, g, snaps, wpa, and the
    postseason's part of the last three. NFL only; None in college or when it can't be computed. Past seasons come from history/nfl/wpa.parquet, so a run grades only this season."""
    if COLLEGE:
        return None
    from . import wpa
    try:
        return wpa.table(st["P"], st["G"], box)
    except Exception as e:   # extra: a missing model or a failed download shouldn't stop the ratings from publishing
        log(f"  WPA skipped: {e!r}")
        return None


def _add_unlisted(d: pd.DataFrame, W: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """``d`` (one row per ``keys``) plus the players who took a snap but have no box-score line, mostly linemen.
    Linemen's and long snappers' games come from the snap counts, since a box score lists them only for a tackle or a
    fumble."""
    w = W.groupby(keys).agg(name=("name", "last"), grp=("grp", "last"), g=("g", "sum"), snaps=("snaps", "sum"), team_id=("team_id", "last"))
    at = pd.MultiIndex.from_frame(d[keys]) if len(keys) > 1 else pd.Index(d[keys[0]])
    d = d.assign(snaps=w["snaps"].reindex(at).to_numpy(), grp=w["grp"].reindex(at).to_numpy())
    line = d["grp"].isin(["OL", "LS"]).to_numpy()
    d["g"] = np.where(line, w["g"].reindex(at).to_numpy(), d["g"])
    w = w[~w.index.isin(at)].drop(columns=[k for k in keys if k in w]).reset_index()
    w = w[[c for c in w if c in d]].assign(**{f"{r}_n": 0.0 for r in ("db", "rush", "tgt")})
    return pd.concat([d, w], ignore_index=True) if len(w) else d


def _part(W: pd.DataFrame | None, post: bool) -> pd.DataFrame | None:
    """The regular season's games, snaps, and WPA from ``_wpa``'s table, or the postseason's."""
    if W is None:
        return None
    cols = ("g", "snaps", "wpa")
    W = W.assign(**{c: W[f"post_{c}"] if post else W[c] - W[f"post_{c}"] for c in cols})
    return W[W["g"] > 0]


def _career_total(rows: list[dict], def_prior: float, start: dict | None = None) -> dict:
    """The player's career line from the season rows: games, and for each role the plays, Value, and Impact over every
    play (shrunk once, so a long career outweighs the prior); defense's Value over every game, and its Impact against
    the games-weighted replacement level of its seasons. WPA is the sum. ``start``: his regular-season career line,
    which a postseason one is shrunk toward."""
    start = start or {}
    g = sum(r["g"] for r in rows)
    tot = {"g": g}
    if any("wpa" in r for r in rows):
        tot["wpa"], tot["snaps"] = _r(sum(r.get("wpa", 0.0) for r in rows), 3), sum(r.get("snaps", 0) for r in rows)
    for role in ("db", "rush", "tgt"):
        rs = [r for r in rows if r.get(f"{role}_n")]
        if rs:
            n = sum(r[f"{role}_n"] for r in rs)
            rel = sum(r["_rel_" + role] for r in rs)
            val, imp = players.value_impact(n, rel, g, role, start.get(f"{role}_val"))
            tot.update({f"{role}_n": n, f"{role}_val": _r(val, 3), f"{role}_imp": _r(imp, 2)})
    rs = [r for r in rows if r.get("def_g") and "_def_imp" in r]
    if rs:
        dg = sum(r["def_g"] for r in rs)
        val = defenders.rate(sum(r["_def_epa"] for r in rs), dg, start.get("def_val", def_prior))
        base = sum(r["def_g"] * (r["_def_val"] - r["_def_imp"]) for r in rs) / dg
        tot.update({"def_g": dg, "def_epa": _r(sum(r["_def_epa"] for r in rs), 1), "def_val": _r(val, 2), "def_imp": _r(val - base, 2)})
    return tot


def _players(st, key, TM) -> pd.DataFrame:
    from .parse import load
    S = st["S_now"]
    from .config import FIRST_SEASON
    box = load("players", range(FIRST_SEASON, S + 1))
    if COLLEGE:
        box = box[box["team_id"].isin(set(st["G"]["home_id"]) | set(st["G"]["away_id"]))]
    # the NFL's stats come in two parts, regular season and postseason; in college every game is in the first
    late = set() if COLLEGE else set(st["G"].loc[st["G"]["stype"] == 3, "event_id"].astype(str))
    parts = (False, True) if late else (False,)
    is_late = box["event_id"].astype(str).isin(late)
    boxes = {k: box[is_late == k] for k in parts}
    early = set(st["P"]["event_id"].astype(str)) - late if late else None
    reps = {k: players.role_epa(st["P"], late if k else early, st.get("finals"), st.get("members")) for k in parts}
    first = players.season_values(reps[False])      # what a postseason Value is shrunk toward
    Wall = _wpa(st, box)
    W = {k: _part(Wall, k) for k in parts}
    tabs = {k: players.season_table(boxes[k], reps[k], S, first if k else None) for k in parts}
    if Wall is not None:
        tabs = {k: _add_unlisted(t, W[k][W[k]["season"] == S], ["athlete_id"]) for k, t in tabs.items()}
    tab = tabs[False]
    if late:        # the team he played for last, and a row for anyone whose only games were in the postseason
        t = tabs[True].drop_duplicates("athlete_id").set_index("athlete_id")
        tab["team_id"] = tab["athlete_id"].map(t["team_id"]).fillna(tab["team_id"])
        t = t[~t.index.isin(tab["athlete_id"])].reset_index()
        if len(t):
            t = t[[c for c in ("athlete_id", "name", "team_id", "grp") if c in t]].assign(g=0, db_n=0.0, rush_n=0.0, tgt_n=0.0)
            tab = pd.concat([tab, t], ignore_index=True)
    TEAMS = list(key)
    rost = pd.DataFrame(st["rosters"] if st.get("rosters") else espn.rosters(TEAMS))   # fetched once, in the pipeline
    info = rost.drop_duplicates("id").set_index("id") if len(rost) else pd.DataFrame()
    tab["pos"] = tab["athlete_id"].map(info["pos"]) if len(info) else None
    tab["on_roster"] = tab["athlete_id"].isin(info.index) if len(info) else False
    # position fallback from what the player did
    fb = np.where(tab["db_n"] > 20, "QB", np.where(tab["rush_n"] > tab["tgt_n"], "RB", np.where(tab["tgt_n"] > 0, "WR",
                  np.where(tab["fga"].fillna(0) > 0, "K", np.where(tab["punts"].fillna(0) > 0, "P", "DEF")))))
    if "grp" in tab:        # the snap counts' position group, for a player who's off the roster now
        tab["pos"] = tab["pos"].fillna(tab["grp"].map({g: g for g in ("QB", "RB", "WR", "TE", "OL", "DL", "LB", "DB", "K", "P", "LS")}))
    tab["pos"] = tab["pos"].fillna(pd.Series(fb, index=tab.index))
    tab["team"] = tab["team_id"].map(key)
    pos_of = tab.set_index("athlete_id")["pos"].to_dict()
    # defenders: EPA credited from the play text (defenders.py), this season, every team the player played for
    dv = defenders.build(st["P"], box, offense=st.get("finals"), post=late)
    def_prior = dv.attrs.get("prior", 0.0) if len(dv) else 0.0
    off_pos = {"QB", "RB", "FB", "WR", "TE", "K", "PK", "P", "LS", "OT", "G", "C", "OL", "T", "OG"}   # their tackles are on kicks
    start, repl = def_prior, None
    tabs[False] = tab
    for k in parts:
        t = tabs[k]
        cur = dv[(dv["season"] == S) & (dv["post"] == k)].groupby("athlete_id")[["def_epa", "g"]].sum() if len(dv) else pd.DataFrame(columns=["def_epa", "g"])
        pos = t["athlete_id"].map(pos_of)
        is_def = ~pos.isin(off_pos)
        t["def_g"] = t["athlete_id"].map(cur["g"]).where(is_def)
        t["def_epa"] = t["athlete_id"].map(cur["def_epa"]).where(is_def)
        if k:       # the postseason starts from his regular season, and is measured against its replacement level
            start = t["athlete_id"].map(tab.set_index("athlete_id")["def_val"]).fillna(def_prior)
        t["def_val"] = defenders.rate(t["def_epa"], t["def_g"], start) if len(dv) else np.nan
        repl = repl or (defenders.replacement(t["def_val"], pos, t["def_g"].fillna(0)) if len(dv) else None)
        t["def_imp"] = defenders.impact(t["def_val"], pos, t["def_g"], repl) if len(dv) else np.nan
    if not COLLEGE:
        tab = contracts.attach(tab, S)
    wnow = {k: w[w["season"] == S].groupby("athlete_id")["wpa"].sum().to_dict() if w is not None else {} for k, w in W.items()}

    def stats(r, k) -> dict:
        """One season's stats, from a row of ``tabs[k]``."""
        d = {"g": int(r.g)}
        for c in ("pass_cmp", "pass_att", "pass_yds", "pass_td", "pass_int", "sacked", "rush_att", "rush_yds", "rush_td",
                  "rec", "targets", "rec_yds", "rec_td", "fum_lost", "tackles", "sacks", "tfl", "ints", "pd", "qb_hits",
                  "def_td", "fgm", "fga", "xpm", "xpa", "punts", "punt_yds"):
            v = getattr(r, c)
            if v is not None and not pd.isna(v) and v != 0:
                d[c] = _r(v, 1)
        for role in ("db", "rush", "tgt"):
            n = getattr(r, f"{role}_n")
            if n and n > 0:
                d[f"{role}_n"] = max(1, round(n))
                d[f"{role}_epa"] = _r(getattr(r, f"{role}_epa"), 2)
                d[f"{role}_val"] = _r(getattr(r, f"{role}_val"), 3)
                d[f"{role}_imp"] = _r(getattr(r, f"{role}_imp"), 2)
        if r.athlete_id in wnow[k]:       # wins above an average player, with every team this season
            d["wpa"], d["snaps"] = _r(wnow[k][r.athlete_id], 3), int(r.snaps)
        if r.def_g and not pd.isna(r.def_g) and r.def_g > 0:
            d["def_g"] = int(r.def_g)
            d["def_epa"] = _r(r.def_epa, 1)
            d["def_val"] = _r(r.def_val, 2)
            d["def_imp"] = _r(r.def_imp, 2)
        return d
    post = {r.athlete_id: stats(r, True) for r in tabs[True].itertuples()} if late else {}
    out = []
    for r in tab.itertuples():
        if r.team is None or (pd.isna(r.db_n) and pd.isna(r.tackles)):
            continue
        if COLLEGE and not (r.db_n > 0 or r.rush_n > 0 or r.tgt_n > 0 or (r.tackles or 0) >= 5 or (r.sacks or 0) > 0
                            or (r.ints or 0) > 0 or (r.fga or 0) > 0 or (r.punts or 0) > 0):
            continue    # thousands of college players with a tackle or two
        d = {"id": r.athlete_id, "name": r.name, "team": r.team, "pos": r.pos, **stats(r, False)}
        if not COLLEGE and not pd.isna(getattr(r, "apy", np.nan)):
            d["apy"] = _r(r.apy, 2)
            d["yrs"] = int(r.yrs)
            if not pd.isna(r.score):
                d["k_score"] = int(round(r.score))
                d["pay_rk"], d["imp_rk"], d["grp_n"] = int(r.pay_rk), int(r.imp_rk), int(r.grp_n)
        if r.athlete_id in post:
            d["post"] = post[r.athlete_id]
        out.append(d)
    write("players.json", {"season": S, "players": out})
    # careers: one file per team for the players on its roster now. Each season row carries Value and Impact (and
    # WPA in the NFL) next to the box score, and each player a career line ("total"). The postseason has its own rows
    # and line ("post" and "post_total")
    if len(info):
        pos_of.update(info["pos"].dropna().to_dict())
    if len(dv):
        # Impact by season, against that season's replacement level at the player's position now
        dpos = dv["athlete_id"].map(pos_of)
        repl = {s: defenders.replacement(d["def_val"], dpos[d.index], d["g"]) for s, d in dv[~dv["post"]].groupby("season")}
        dv = dv.assign(def_imp=pd.concat([defenders.impact(d["def_val"], dpos[d.index], d["g"], repl[s]) for s, d in dv.groupby("season")]))
    cars, by_athlete, wteam = {}, {}, {}
    for k in parts:
        car = players.career_table(boxes[k], reps[k])
        if W[k] is not None:
            car = _add_unlisted(car, W[k], ["athlete_id", "season", "team_id"])
        if len(dv):
            car = car.merge(dv.loc[dv["post"] == k, ["athlete_id", "season", "team_id", "def_epa", "def_val", "def_imp", "g"]].rename(
                columns={"g": "def_g"}), on=["athlete_id", "season", "team_id"], how="left")
        car["team"] = car["team_id"].map(key)
        cars[k], by_athlete[k] = car, {a: d.sort_values("season") for a, d in car.groupby("athlete_id")}
        wteam[k] = W[k].set_index(["athlete_id", "season", "team_id"])["wpa"].to_dict() if W[k] is not None else {}
    nm = box.drop_duplicates("athlete_id", keep="last").set_index("athlete_id")["name"].to_dict()
    if Wall is not None:
        nm = {**dict(zip(Wall["athlete_id"], Wall["name"])), **nm}
    first = first.to_dict()

    def career(aid, k) -> list[dict]:
        """A player's season rows, one for each team he played for."""
        rr = []
        for x in by_athlete[k].get(aid, cars[k].iloc[:0]).itertuples():
            row = {"season": int(x.season), "team": x.team, "g": int(x.g)}
            for col in ("pass_cmp", "pass_att", "pass_yds", "pass_td", "pass_int", "sacked", "rush_att", "rush_yds", "rush_td",
                        "rec", "targets", "rec_yds", "rec_td", "tackles", "sacks", "tfl", "ints", "pd", "fgm", "fga"):
                v = getattr(x, col)
                if v is not None and not pd.isna(v) and v != 0:
                    row[col] = _r(v, 1)
            for role in ("db", "rush", "tgt"):
                n = getattr(x, f"{role}_n", None)
                if n is not None and not pd.isna(n) and n > 0:
                    rel = getattr(x, f"{role}_epa_rel")
                    val, imp = players.value_impact(n, rel, x.g, role, first.get((role, x.season, aid)) if k else None)
                    row.update({f"{role}_n": max(1, round(n)), f"{role}_val": _r(val, 3), f"{role}_imp": _r(imp, 2),
                                f"_rel_{role}": float(rel)})
            w = wteam[k].get((aid, int(x.season), x.team_id))
            if w is not None:
                row["wpa"], row["snaps"] = _r(w, 3), int(x.snaps)
            dg = getattr(x, "def_g", None)
            if dg is not None and not pd.isna(dg) and dg > 0 and pos_of.get(aid) not in off_pos:
                row.update({"def_g": int(dg), "def_epa": _r(x.def_epa, 1), "def_val": _r(x.def_val, 2),
                            "_def_epa": float(x.def_epa), "_def_val": float(x.def_val)})
                if not pd.isna(x.def_imp):
                    row["def_imp"], row["_def_imp"] = _r(x.def_imp, 2), float(x.def_imp)
            rr.append(row)
        return rr
    known = set(tab["athlete_id"]).union(*(c["athlete_id"] for c in cars.values()))
    show = lambda rows: [{k: v for k, v in r.items() if not k.startswith("_")} for r in rows]  # noqa: E731
    for t in TEAMS:
        ids = set(rost[rost["team_id"] == t]["id"]) if len(rost) else set(tab[tab["team_id"] == t]["athlete_id"])
        ids &= known
        res = {}
        for aid in ids:
            rr = career(aid, False)
            total = _career_total(rr, def_prior) if rr else None
            i = info.loc[aid].to_dict() if len(info) and aid in info.index else {}
            res[aid] = {"name": i.get("name") or nm.get(aid), "pos": i.get("pos"), "jersey": i.get("jersey"), "age": i.get("age"),
                        "exp": i.get("exp"), "height": i.get("height"), "weight": i.get("weight"), "college": i.get("college"),
                        "headshot": i.get("headshot"), "status": i.get("status"), "career": show(rr), "total": total}
            pr = career(aid, True) if late else []
            if pr:
                res[aid].update({"post": show(pr), "post_total": _career_total(pr, def_prior, total)})
        write(f"players/{slug(key[t])}.json", {"team": key[t], "players": res})
    return pd.DataFrame(out).drop(columns="post", errors="ignore")      # team pages show the regular season


# Bowls the way they're written. The game notes put a sponsor in front of the ones with a name of their own, and some
# notes are in capitals.
BOWLS = ("Alamo", "Arizona", "Armed Forces", "Bahamas", "Birmingham", "Boca Raton", "Cactus", "Camellia", "Celebration", "Citrus",
         "Cotton", "Cure", "Famous Idaho Potato", "Fenway", "Fiesta", "Fight Hunger", "First Responder", "Frisco", "Gasparilla", "Gator",
         "Hawaii", "Heart of Dallas", "Holiday", "Humanitarian", "Independence", "LA", "Las Vegas", "Liberty", "Miami Beach", "Military",
         "Montgomery", "Motor City", "Music City", "Myrtle Beach", "New Mexico", "New Orleans", "Orange", "Peach", "Pinstripe",
         "Poinsettia", "Puerto Rico", "Rose", "Salute to Veterans", "San Juan", "St. Petersburg", "Sugar", "Sun", "Texas",
         "BBVA Compass", "Chick-fil-A", "EagleBank", "GMAC", "GoDaddy", "GoDaddy.com", "LendingTree", "Papajohns.com", "TaxSlayer", "TicketCity")
PRO_ROUND = {"Wild Card": "wild-card round", "Divisional": "divisional round", "Conference": "{conf} title game"}


def bowl_name(note: str) -> str:
    """A bowl without its sponsor: "R+L CARRIERS NEW ORLEANS BOWL" is the New Orleans Bowl. One that's only named for a
    sponsor keeps that name."""
    s = re.split(r"\W+pres(?:ented|\.) by ", re.sub("hawai['\u02bb\u2019]i", "Hawaii", note, flags=re.I), flags=re.I)[0]
    names = "|".join(map(re.escape, BOWLS))
    if m := re.search(rf"\b({names}) bowl\b", s, re.I) or re.search(rf"\bbowl (?:of )?({names})$", s, re.I):
        return next(b for b in BOWLS if b.lower() == m[1].lower()) + " Bowl"
    return re.sub("[A-Z]{2,}", lambda w: w[0].capitalize(), s)


def season_end(rnd: str | None, note, won: bool, alive: bool, conf: str) -> str:
    """How a team's season ended, in a few words, from its last postseason game. `alive` means it has another one to play."""
    n = note.lower() if isinstance(note, str) else ""
    did = "Won" if won else "Lost"
    if rnd == "FCS Playoffs" or "ncaa division i football championship" in n:
        if won:
            return "In the FCS playoffs" if alive else "Won FCS title"
        return "Lost FCS semifinal" if "semifinal" in n else "Lost FCS title game" if rnd != "FCS Playoffs" else "Lost in FCS playoffs"
    if rnd == "CFP Championship":
        return "Won national title" if won else "Lost national title game"
    if rnd in ("Bowl", None):
        return f"{did} {bowl_name(note) if n else 'bowl game'}"
    if rnd in PRO_ROUND:
        return f"{did} {PRO_ROUND[rnd].format(conf=conf)}"
    return f"{did} CFP {rnd[4:].lower()}" if str(rnd).startswith("CFP ") else f"{did} {rnd}"


def _teams(st, key, TM, rows, results, upcoming, PH, pl, sty):
    S = st["S_now"]
    G = st["G"]
    fin = st["finals"][st["finals"]["gp"] > 0]      # ratings.fill_finals adds teams that didn't play
    by_season = {s: d for s, d in G.groupby("season")}
    fin_by = {t: d for t, d in fin.groupby("team")}
    games_by: dict[str, list] = {}
    for g in results + upcoming:
        games_by.setdefault(g["home"], []).append(g)
        games_by.setdefault(g["away"], []).append(g)
    pl_by: dict[str, list] = {}
    for p in pl.to_dict("records"):
        pl_by.setdefault(p["team"], []).append(p)
    style_now = {x["team"]: x for x in json.loads((SITE_DATA / "style.json").read_text())["seasons"].get(str(S), [])}
    PH_by = {t: d for t, d in PH.groupby("team")}
    calls = {} if COLLEGE else _fourth_downs(st, results)
    for r in rows:
        t = r["id"]
        sched = sorted(games_by.get(r["team"], []), key=lambda g: g["date"])
        hist = []
        for s, f in fin_by.get(t, fin.iloc[:0]).groupby("season"):
            Gs = by_season.get(s, G.iloc[:0])
            w, l, ti = _record(Gs, t)
            post = Gs[(Gs["stype"] == 3) & ((Gs["home_id"] == t) | (Gs["away_id"] == t))]
            res = None
            if len(post):
                last = post.sort_values("date").iloc[-1]
                res = season_end(last["round"], last.get("note"), (last["home_pts"] > last["away_pts"]) == (last["home_id"] == t),
                                 s == S and any(g.get("home_pts") is None for g in sched), r.get("conf") or "")
            hist.append({"season": int(s), "w": w, "l": l, "t": ti, "net": _r(float(f["pts_o"].iloc[0] - f["pts_d"].iloc[0]), 1),
                         "epa_net": _r(float(f["epa_o"].iloc[0] - f["epa_d"].iloc[0]), 3), "post": res})
        roster = sorted(pl_by.get(r["team"], []),
                        key=lambda p: -max([p.get(f"{k}_imp") or -9 for k in ("db", "rush", "tgt")] + [-9]))
        ident = [style_now[r["team"]]] if r["team"] in style_now else []
        inj = [{"player": i["name"], "pos": i["pos"], "status": i["status"], "detail": i["detail"]}
               for i in st["inj"] if i.get("team_id") == t]
        write(f"teams/{r['slug']}.json", {"team": r, "schedule": sched,
                                          "power": [[w, p] for w, p in PH_by.get(t, PH.iloc[:0]).sort_values("wk")[["wk", "power"]].itertuples(index=False)],
                                          "history": hist, "players": roster, "identity": ident[0] if ident else None,
                                          "injuries": inj, **({"fourth": calls[str(t)]} if str(t) in calls else {})})


def _fourth_downs(st, results: list[dict]) -> dict[str, dict]:
    """Each team's 4th-down choices this season (fourth.season), priced with the forecasts its game pages use, and its rank by
    wins given up (1 is the fewest)."""
    from . import fourth
    try:
        d = fourth.season(st["P"], st["G"], pd.Series({g["id"]: g["margin"] for g in results}, dtype=float))
    except Exception as e:      # extra: a failure here shouldn't stop the team pages from publishing
        log(f"  4th downs skipped: {e!r}")
        return {}
    return {t: {**v, "rank": 1 + sum(o["cost"] < v["cost"] for o in d.values())} for t, v in d.items()}
