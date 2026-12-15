"""The edge model: what our forecast says about a game beyond its betting line.

The game models never see a line. This is a separate layer on top of them. For games with a sportsbook's closing
line, it fits the residual, result minus line, on the gap between our forecast and the line:

    spread:  home margin + home line   =  b * (our home margin + home line)
    total:   points - total line       =  b * (our total - total line)

b is one number per market, fit through the origin on the season-ahead backtest (artifacts/<league>/backtest.pkl),
so every forecast in it was made by models that hadn't seen that season. b = 1 would mean our forecast is right and
the line adds nothing; b = 0 would mean the line already holds everything our forecast knows. sd is the spread of
the residual, so P(our side beats the line) = Phi(b * |gap| / sd). cap is the 99th percentile of |gap|: past it,
a bigger gap is more likely missing news than a bigger edge.

fit() also replays the rule season by season (b, sd, and cap from earlier seasons only) and counts wins and losses at -110, for
every pick and for the picks whose expected return is positive. artifacts/<league>/edge.json holds the result. The
simulated-bet record (hoop2vec/bets.py in the hoop2vec repository) reads it from this repository's main branch.

The backtest has to be free of hindsight for b to mean anything. research/edge.md has the case that showed it: when
a game's quarterback was the passer with the most dropbacks, which is only known afterward, the NFL's b was 0.28.
With the quarterback who took the first dropback, it's 0.12.

The market-aware total (total_market) puts the two together for totals: the current line plus b times our gap to
it, with b from the total market above. It's fit and graded on the games whose opening and closing totals are in
history/<league>/totals.parquet (lines.build_totals). The same fit reports how much of a line move shows up in the
final (from the open, and after the close), which is why the forecast follows the current line and nothing else
from the market. export.py puts it on every game with a total line, and stores it with each pre-kickoff forecast.

    python -m hike2vec.edge [--nfl|--cfb]      refit from the stored backtest and print the replay
"""
from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd

PRICE = -110.0
MIN_TRAIN_SEASONS = 3
MODELS = ("numberfire", "teamrankings", "accuscore")      # line providers that are other models, not books
NOT_BOOKS = ("consensus",) + MODELS


def _phi(x):
    return 0.5 * (1.0 + np.vectorize(math.erf)(np.asarray(x, float) / math.sqrt(2.0)))


def slope(gap: np.ndarray, resid: np.ndarray) -> tuple[float, float]:
    """Least squares through the origin, and its standard error (robust to unequal variance)."""
    sxx = float((gap ** 2).sum())
    if sxx <= 0:
        return 0.0, float("nan")
    b = float((gap * resid).sum() / sxx)
    se = float(np.sqrt(((gap * (resid - b * gap)) ** 2).sum()) / sxx)
    return b, se


def record(side: np.ndarray, resid: np.ndarray, price: float = PRICE) -> dict:
    """Wins, losses, and return per unit risked for picks on ``side`` (+1 or -1) graded on ``resid``."""
    w = int(((side * resid) > 0).sum())
    l = int(((side * resid) < 0).sum())
    pay = 100.0 / -price if price < 0 else price / 100.0
    return {"n": w + l, "w": w, "l": l, "win": round(w / (w + l), 4) if w + l else None,
            "roi": round((w * pay - l) / (w + l), 4) if w + l else None}


def fit_market(gap, resid, season, price: float = PRICE) -> dict | None:
    """b, sd, and cap for one market, plus the season-by-season replay."""
    d = pd.DataFrame({"gap": np.asarray(gap, float), "resid": np.asarray(resid, float), "season": np.asarray(season)}).dropna()
    if len(d) < 200:
        return None
    b, se = slope(d["gap"].to_numpy(), d["resid"].to_numpy())
    sd = float(d["resid"].std())
    cap = float(np.ceil(d["gap"].abs().quantile(0.99)))
    seasons = sorted(d["season"].unique())
    pay = 100.0 / -price
    picks, bets = [], []
    for S in seasons[MIN_TRAIN_SEASONS:]:
        tr, te = d[d["season"] < S], d[d["season"] == S]
        b_s, _ = slope(tr["gap"].to_numpy(), tr["resid"].to_numpy())
        sd_s = float(tr["resid"].std())
        cap_s = float(np.ceil(tr["gap"].abs().quantile(0.99)))      # from earlier seasons too, like b and sd
        g = te["gap"].to_numpy()
        p = _phi(max(b_s, 0.0) * np.minimum(np.abs(g), cap_s) / sd_s)
        ev = p * pay - (1 - p)
        x = te.assign(side=np.sign(g), bet=(ev > 0) & (np.abs(g) <= 2 * cap_s))
        picks.append(x[x["side"] != 0])
    out = {"b": round(max(b, 0.0), 4), "b_se": round(se, 4), "sd": round(sd, 2), "cap": cap, "n": int(len(d)),
           "seasons": [int(seasons[0]), int(seasons[-1])]}
    if picks:
        P = pd.concat(picks)
        B = P[P["bet"]]
        out["replay"] = {"seasons": [int(P["season"].min()), int(P["season"].max())],
                         "bets": record(B["side"].to_numpy(), B["resid"].to_numpy(), price),
                         "picks": record(P["side"].to_numpy(), P["resid"].to_numpy(), price)}
    return out


def table(bt: pd.DataFrame, lines: pd.DataFrame, close: pd.DataFrame | None) -> pd.DataFrame:
    """The backtest's games with a sportsbook line: gaps and residuals for the spread and the total. A spread counts
    when it's in lines_close.parquet (the books' median close, 2014-2023) or its provider is a sportsbook. Totals have
    no multi-book close, so they use the stored total unless another model posted it. Before 2025 that's a consensus
    number, which is sometimes the opener."""
    bt = bt.drop(columns=[c for c in ("home_line", "total_line", "line_provider") if c in bt]).assign(event_id=bt["event_id"].astype(str))
    ln = lines.assign(event_id=lines["event_id"].astype(str)).drop_duplicates("event_id", keep="last")
    t = bt.merge(ln[["event_id", "home_line", "total_line", "line_provider"]], on="event_id", how="left")
    prov = t["line_provider"].fillna("").str.lower()
    book = (prov != "") & ~prov.apply(lambda s: any(k in s for k in NOT_BOOKS))
    hl = t["home_line"].astype(float).where(book)
    if close is not None and len(close):       # the books' median close wins wherever there is one
        c = close.dropna(subset=["home_line"]).assign(event_id=lambda x: x["event_id"].astype(str)).drop_duplicates("event_id")
        hl = t["event_id"].map(dict(zip(c["event_id"], c["home_line"].astype(float)))).fillna(hl)
    tl = t["total_line"].astype(float).where((t["total_line"].astype(float) > 20)
                                             & ~prov.apply(lambda s: any(k in s for k in MODELS)))
    t["gap_spread"], t["resid_spread"] = t["blend"] + hl, t["margin"] + hl
    t["gap_total"], t["resid_total"] = t["total_pred"] - tl, t["total"] - tl
    return t


def market_total(line, ours, b: float):
    """The market-aware total: the current line, moved b of the way toward our total. NaN where there's no line."""
    line, ours = np.asarray(line, float), np.asarray(ours, float)
    return line + max(float(b), 0.0) * (ours - line)


def fit_market_total(bt: pd.DataFrame, totals: pd.DataFrame | None) -> dict | None:
    """Grade the market-aware total on the backtest games with an opening and closing total. b for each season comes
    from earlier seasons only (the first season with a line just uses the close). Also reports the slope of the final
    minus the open on the line move, and of the final minus the close on the same move: about 1 and about 0 mean the
    close has already priced the move."""
    if totals is None or not len(totals):
        return None
    d = bt[["season", "event_id", "total_pred", "total"]].assign(event_id=bt["event_id"].astype(str)).merge(
        totals.assign(event_id=totals["event_id"].astype(str))[["event_id", "total_open", "total_close"]], on="event_id")
    d = d.dropna(subset=["total_pred", "total", "total_open", "total_close"])
    if len(d) < 200:
        return None
    gap, res = (d["total_pred"] - d["total_close"]).to_numpy(), (d["total"] - d["total_close"]).to_numpy()
    move = (d["total_close"] - d["total_open"]).to_numpy()
    seasons = sorted(d["season"].unique())
    mkt = np.full(len(d), np.nan)
    for S in seasons:
        tr, te = (d["season"] < S).to_numpy(), (d["season"] == S).to_numpy()
        b_s = max(slope(gap[tr], res[tr])[0], 0.0) if tr.sum() >= 200 else 0.0
        mkt[te] = market_total(d.loc[te, "total_close"], d.loc[te, "total_pred"], b_s)
    rmse = lambda p: round(float(np.sqrt(((p - d["total"].to_numpy()) ** 2).mean())), 3)  # noqa: E731
    b_c, se_c = slope(gap, res)
    b_o, se_o = slope((d["total_pred"] - d["total_open"]).to_numpy(), (d["total"] - d["total_open"]).to_numpy())
    m_o, m_o_se = slope(move, (d["total"] - d["total_open"]).to_numpy())
    m_c, m_c_se = slope(move, res)
    return {"n": int(len(d)), "seasons": [int(seasons[0]), int(seasons[-1])],
            "b_close": round(b_c, 4), "b_close_se": round(se_c, 4), "b_open": round(b_o, 4), "b_open_se": round(se_o, 4),
            "move_from_open": round(m_o, 3), "move_from_open_se": round(m_o_se, 3),
            "move_after_close": round(m_c, 3), "move_after_close_se": round(m_c_se, 3),
            "rmse": {"ours": rmse(d["total_pred"]), "open": rmse(d["total_open"]), "close": rmse(d["total_close"]),
                     "market_aware": rmse(mkt)}}


def fit(bt: pd.DataFrame, lines: pd.DataFrame, close: pd.DataFrame | None, league: str, when: str,
        totals: pd.DataFrame | None = None) -> dict:
    t = table(bt, lines, close)
    out = {"league": league, "fit": when, "price": PRICE,
           "what": "residual = b * (our forecast - the line), fit on the season-ahead backtest against sportsbook lines"}
    for m in ("spread", "total"):
        r = fit_market(t[f"gap_{m}"], t[f"resid_{m}"], t["season"])
        if r:
            out[m] = r
    tm = fit_market_total(bt, totals)
    if tm and "total" in out:
        out["total_market"] = {"what": "the current total line + b * (our total - the line), b from the total market",
                               "b": out["total"]["b"], **tm}
    return out


def run() -> dict:
    """Refit from the stored backtest and write artifacts/<league>/edge.json."""
    from .config import ARTIFACTS, HIST, LEAGUE, today
    from .lines import CLOSE, TOTALS
    bt = pd.read_pickle(ARTIFACTS / "backtest.pkl")
    lines = pd.read_parquet(HIST / "lines.parquet")
    close = pd.read_parquet(CLOSE) if CLOSE.exists() else None
    totals = pd.read_parquet(TOTALS) if TOTALS.exists() else None
    out = fit(bt, lines, close, LEAGUE, str(today()), totals)
    (ARTIFACTS / "edge.json").write_text(json.dumps(out, indent=1) + "\n")
    from .model_cards import stamp
    stamp("edge")  # the Edge model card's "Last trained" date
    return out


if __name__ == "__main__":
    import os
    import sys
    for a in sys.argv[1:]:
        if a in ("--nfl", "--cfb"):
            os.environ["HIKE2VEC_LEAGUE"] = a[2:]
    print(json.dumps(run(), indent=1))
