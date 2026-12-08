"""A home-built DVOA for the NFL: every play's success value against the league average for its situation,
then adjusted for the opponent.

1. Success value. A play is a success if it gains 45 percent of the yards to go on first down, 60 percent on second,
   and all of them on third or fourth. A success is worth 1, plus 0.075 for each yard past the mark (up to 40),
   0.3 more for a first down and 1 more for a touchdown. Interceptions cost 3.75. Every fumble costs 1.8 (3.3 for a
   lost fumble times the 55 percent of fumbles the defense recovers), whoever recovers it. The constants come
   from a regression of EPA on these pieces, 2008 to 2011 only, scaled so a plain success is 1.
2. Situation baseline. A boosted-tree model predicts a play's success value from down, distance, field position,
   score margin, time left in the game, and the half. Each season's baseline is fit only on earlier seasons.
3. Value over average: success value minus the baseline, averaged per team-game, for offense (and the same plays
   from the defense's side).
4. Opponent adjustment: the same weighted ridge regression the site uses for adjusted points and EPA, with a
   four-week half-life, solved before every week (ratings.snapshots).
Ratings are reported as a percent of the league's average success value per play, like DVOA.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

PER_YD, FIRST, TD, INT, FUM_LOST, P_LOST = 0.075, 0.3, 1.0, 3.75, 3.3, 0.55


def scrimmage(P: pd.DataFrame) -> pd.DataFrame:
    """Passes and runs with a down and an offense, no kneels, spikes or plays wiped out by a penalty."""
    m = P["kind"].isin(["pass", "rush"]) & P["down"].between(1, 4) & P["yl100"].between(1, 99) & P["off"].notna() \
        & ~P["kneel"] & ~P["spike"] & ~P["no_play"] & P["togo"].gt(0)
    return P[m].copy()


def success_value(o: pd.DataFrame, fumble_neutral: bool = True) -> np.ndarray:
    g = o["yds"].fillna(0).astype(float).to_numpy()
    need = o["togo"].clip(lower=1).astype(float).to_numpy()
    down = o["down"].to_numpy()
    thr = np.select([down == 1, down == 2], [0.45, 0.6], 1.0) * need
    intc = o["interception"].to_numpy(bool)
    lost = o["fumble_lost"].to_numpy(bool)
    fum = o["text"].fillna("").str.lower().str.contains("fumble").to_numpy() | lost
    to = intc | lost
    td = o["td"].to_numpy(bool) & ~to
    if fumble_neutral:   # a fumble's yards still count, and every fumble costs its average price
        s = (g >= thr) & ~intc
        v = s * (1 + PER_YD * np.minimum(np.maximum(g - thr, 0), 40)) + FIRST * ((g >= need) & ~intc & ~td) + TD * td
        v = np.where(intc, -INT, v) - fum * FUM_LOST * P_LOST
    else:
        s = (g >= thr) & ~to
        v = s * (1 + PER_YD * np.minimum(np.maximum(g - thr, 0), 40)) + FIRST * ((g >= need) & ~to & ~td) + TD * td
        v = np.where(intc, -INT, np.where(lost, -FUM_LOST, v))
    return v


def situation(o: pd.DataFrame) -> pd.DataFrame:
    """Score margin before the play (offense's view) and seconds left in regulation."""
    pre_h = o["hs_c"] - o["dh"].fillna(0).clip(lower=0)
    pre_a = o["as_c"] - o["da"].fillna(0).clip(lower=0)
    sd = np.where(o["is_home"] == 1, pre_h - pre_a, pre_a - pre_h)
    q = o["q"].fillna(1).astype(float)
    gsec = np.where(q <= 4, (4 - q) * 900 + o["clock"].fillna(0), 0)
    return pd.DataFrame({"sd": np.clip(sd, -28, 28), "gsec": gsec}, index=o.index)


def _X(o, full: bool) -> np.ndarray:
    cols = [o["down"].astype(float), o["togo"].clip(1, 30).astype(float), o["yl100"].astype(float)]
    if full:
        cols += [o["sd"].astype(float), o["gsec"].astype(float), o["half"].astype(float)]
    return np.column_stack(cols)


def baseline(o: pd.DataFrame, col: str = "sv", full: bool = True, first_fit: int = 2008) -> np.ndarray:
    """Expected value of ``col`` for every play's situation, from a model fit only on earlier seasons."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    out = np.full(len(o), np.nan)
    seasons = sorted(o["season"].unique())
    for S in seasons:
        tr = o[o["season"] < S] if S > first_fit else o[o["season"] == S]
        m = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.08, max_leaf_nodes=31, min_samples_leaf=400,
                                          random_state=0).fit(_X(tr, full), tr[col].to_numpy(float))
        te = (o["season"] == S).to_numpy()
        out[te] = m.predict(_X(o[te], full))
    return out


def team_games(tg: pd.DataFrame, o: pd.DataFrame, cols: dict[str, str]) -> pd.DataFrame:
    """Add per-team-game offensive averages of each play column (cols: new name -> play column) to ratings.team_games."""
    agg = o.groupby(["event_id", "off"]).agg(**{k: (v, "mean") for k, v in cols.items()}, n_dv=("sv", "size"))
    agg = agg.reset_index().rename(columns={"off": "team"})
    return tg.merge(agg, on=["event_id", "team"], how="left")


def snapshots(tg: pd.DataFrame, stats: list[str], lam: float = 2.5, wcol: str | None = "n_dv", half_life=4.0):
    """ratings.snapshots for new stats only (offense and defense, point in time, plus each season's final)."""
    from hike2vec import ratings
    keep = (ratings.STATS, dict(ratings.LAMBDA), dict(ratings.WEIGHT), ratings.HALF_LIFE)
    try:
        ratings.STATS = list(stats)
        ratings.HALF_LIFE = half_life
        for s in stats:
            ratings.LAMBDA[s] = lam
            ratings.WEIGHT[s] = wcol
        return ratings.snapshots(tg)
    finally:
        ratings.STATS, ratings.LAMBDA, ratings.WEIGHT, ratings.HALF_LIFE = keep


def special_teams(P: pd.DataFrame) -> pd.DataFrame:
    """Every kickoff, punt and field goal try, valued for the kicking team in points and compared with the average
    kick of its type in earlier seasons. Punts and field goals use their EPA. A kickoff's value is minus the
    receiving team's expected points at its first snap (or the points scored on the return). Returns one row per
    kick: event_id, team (the kicking team), season, kind, value."""
    p = P.reset_index(drop=True)
    low = p["text"].fillna("").str.lower()
    sp = (p["kind"] == "special").to_numpy()
    typ = np.select([low.str.contains(" kicks ") & ~low.str.contains("onside"), low.str.contains(" punts "),
                     low.str.contains("field goal")], ["ko", "punt", "fg"], "")
    ep = p["ep"].to_numpy(float)
    ev = p["event_id"].to_numpy()
    off = p["off"].astype(object).to_numpy()
    has = ~np.isnan(ep)
    nxt = np.full(len(p), -1)
    last = -1
    for j in range(len(p) - 1, -1, -1):
        if j < len(p) - 1 and ev[j] != ev[j + 1]:
            last = -1
        nxt[j] = last
        if has[j]:
            last = j
    ko = sp & (typ == "ko")
    v = np.full(len(p), np.nan)
    j = np.where(ko & (nxt >= 0))[0]
    e1 = ep[nxt[j]]
    same = off[nxt[j]] == off[j]                      # the kicking team has the ball next (onside, muffed return)
    v[j] = np.where(same, e1, -e1)
    pts = p["pts_off"].to_numpy(float)
    v = np.where(ko & (pts != 0), pts, v)
    pf = sp & np.isin(typ, ["punt", "fg"])
    v = np.where(pf, p["epa"].to_numpy(float), v)
    out = pd.DataFrame({"event_id": ev, "team": off, "season": p["season"].to_numpy(), "kind": typ, "value": v})
    out = out[(sp & (typ != "")) & ~np.isnan(v) & pd.notna(off)]
    # compare with the average kick of the same type in earlier seasons (the first season with itself)
    mean = out.groupby(["kind", "season"])["value"].agg(["sum", "count"]).reset_index().sort_values("season")
    mean[["cs", "cc"]] = mean.groupby("kind")[["sum", "count"]].cumsum() - mean[["sum", "count"]].to_numpy()
    mean["avg"] = np.where(mean["cc"] > 0, mean["cs"] / mean["cc"].clip(lower=1), mean["sum"] / mean["count"])
    out = out.merge(mean[["kind", "season", "avg"]], on=["kind", "season"])
    out["value"] = out["value"] - out["avg"]
    return out.drop(columns="avg")
