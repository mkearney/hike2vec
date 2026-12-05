"""Do some quarterbacks rise (or shrink) in big games? The NFL half of hoop2vec's research/big_games.md.

    python research/big_games.py [QB_GAMES.parquet GAMES.parquet]

Inputs: one row per quarterback per game (qb.qb_games) and the games table (pipeline.load_games), for 2008-2026.
Without arguments they're rebuilt from the local ESPN cache (python -m hike2vec daily fills it) and written to
research/results/big_games/. Findings are in research/big_games.md.

A quarterback's value in a game is EPA per play above the league's average for that season (dropbacks plus designed
runs), adjusted for the opposing defense. Each situation is compared with the same quarterback's other games in the
same season. Then two questions. Is there more spread in quarterbacks' playoff (or division, or prime-time) bumps
than noise gives? And does a quarterback's bump in one season predict the bump the next time?
The team side uses the closing line as the forecast: if underdogs in division games beat the line, the market
misses something.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "research" / "results" / "big_games"
RNG = np.random.default_rng(20261205)
MIN_PLAYS = 10  # quarterback-games with fewer plays are dropped

# ESPN team id -> division (unchanged since the 2002 realignment; ids follow franchises through moves)
DIV = {"2": "AE", "15": "AE", "17": "AE", "20": "AE", "33": "AN", "4": "AN", "5": "AN", "23": "AN",
       "34": "AS", "11": "AS", "30": "AS", "10": "AS", "7": "AW", "12": "AW", "13": "AW", "24": "AW",
       "6": "NE", "19": "NE", "21": "NE", "28": "NE", "3": "NN", "8": "NN", "9": "NN", "16": "NN",
       "1": "NS", "29": "NS", "18": "NS", "27": "NS", "22": "NW", "14": "NW", "25": "NW", "26": "NW"}


def build_inputs():
    from hike2vec import epa, parse, pipeline, qb
    seasons = range(2008, 2027)
    events = pipeline.refresh(seasons, offline=True)
    G, _ = pipeline.load_games(events, seasons)
    P = parse.load("plays", seasons)
    P = epa.prepare(P, G)
    P = epa.add_epa(P, epa.load_model())
    qg = qb.qb_games(P, G, parse.load("players", seasons))
    OUT.mkdir(parents=True, exist_ok=True)
    G.to_parquet(OUT / "games.parquet", index=False)
    qg.to_parquet(OUT / "qb_games.parquet", index=False)
    return qg, G


def team_games(G: pd.DataFrame) -> pd.DataFrame:
    g = G[G["home_pts"].notna()].copy()
    g["home_id"], g["away_id"] = g["home_id"].astype(str), g["away_id"].astype(str)
    kick = pd.to_datetime(g["date"], utc=True).dt.tz_convert("America/New_York")
    g["prime"] = (kick.dt.hour >= 19) | ((kick.dt.dayofweek != 6) & (kick.dt.hour >= 18))  # night games
    rows = []
    for me, op, sgn in (("home", "away", 1), ("away", "home", -1)):
        rows.append(pd.DataFrame({
            "event_id": g["event_id"].astype(str), "season": g["season"], "date": pd.to_datetime(g["date"], utc=True),
            "stype": g["stype"], "team": g[f"{me}_id"], "opp": g[f"{op}_id"], "home": float(sgn > 0) * ~g["neutral"],
            "margin": sgn * (g["home_pts"] - g["away_pts"]), "line_margin": -sgn * g["home_line"],
            "prime": g["prime"]}))
    t = pd.concat(rows, ignore_index=True)
    t["away"] = ((t["home"] == 0) & ~t["event_id"].isin(set(g.loc[g["neutral"], "event_id"].astype(str)))).astype(float)
    t["playoffs"] = t["stype"].astype(str).eq("3")
    t["regular"] = t["stype"].astype(str).eq("2")
    t["division"] = t["regular"] & (t["team"].map(DIV) == t["opp"].map(DIV)) & t["team"].map(DIV).notna()
    t["won"] = t["margin"] > 0
    t = t.sort_values(["season", "team", "opp", "date"])
    t["meeting"] = t.groupby(["season", "team", "opp"]).cumcount()
    prev = t.groupby(["season", "team", "opp"])["won"].shift(1)
    t["revenge"] = t["meeting"].gt(0) & prev.eq(False)
    t["rematch"] = t["meeting"].gt(0) & t["regular"]
    t = t.sort_values(["season", "team", "date"])
    rk = t[t["regular"]].groupby(["season", "team"]).cumcount(ascending=False)
    t["late_reg"] = False
    t.loc[rk.index[rk < 6], "late_reg"] = True
    t["week_idx"] = t.groupby(["season", "team"]).cumcount() / 17.0
    return t


def demean(X, g, w):
    W = np.bincount(g, weights=w)
    out = np.empty_like(X)
    for j in range(X.shape[1]):
        m = np.bincount(g, weights=w * X[:, j]) / np.maximum(W, 1e-12)
        out[:, j] = X[:, j] - m[g]
    return out


def fe_wls(df, y, xs, group, weight, cluster):
    g = pd.factorize(df[group])[0]
    w = df[weight].to_numpy(float)
    Z = demean(df[[y] + xs].to_numpy(float), g, w)
    yt, Xt = Z[:, 0], Z[:, 1:]
    A = (Xt.T * w) @ Xt
    b = np.linalg.solve(A, (Xt.T * w) @ yt)
    u = yt - Xt @ b
    c = pd.factorize(df[cluster])[0]
    S = np.zeros((c.max() + 1, len(xs)))
    np.add.at(S, c, Xt * (w * u)[:, None])
    Ai = np.linalg.inv(A)
    se = np.sqrt(np.diag(Ai @ (S.T @ S) @ Ai))
    return pd.DataFrame({"coef": b, "se": se}, index=xs), u


def corr_ci(a, b, ids, n_boot=1000):
    r = float(np.corrcoef(a, b)[0, 1])
    u, gi = np.unique(ids, return_inverse=True)
    rs = []
    for _ in range(n_boot):
        cnt = np.bincount(RNG.integers(0, len(u), len(u)), minlength=len(u))
        w = cnt[gi].astype(float)
        if w.sum() < 10:
            continue
        ma, mb = np.average(a, weights=w), np.average(b, weights=w)
        cov = np.average((a - ma) * (b - mb), weights=w)
        rs.append(cov / np.sqrt(np.average((a - ma) ** 2, weights=w) * np.average((b - mb) ** 2, weights=w)))
    lo, hi = np.percentile(rs, [2.5, 97.5])
    return r, float(lo), float(hi)


def main():
    if len(sys.argv) > 2:
        qg, G = pd.read_parquet(sys.argv[1]), pd.read_parquet(sys.argv[2])
    elif (OUT / "qb_games.parquet").exists():
        qg, G = pd.read_parquet(OUT / "qb_games.parquet"), pd.read_parquet(OUT / "games.parquet")
    else:
        qg, G = build_inputs()
    t = team_games(G)
    res = {}
    # --- quarterbacks
    q = qg.copy()
    q["event_id"], q["off"] = q["event_id"].astype(str), q["off"].astype(str)
    q["plays"] = q["db"] + q["runs"]
    q = q[q["plays"] >= MIN_PLAYS]
    q["y"] = (q["epa_rel"] + q["run_rel"]) / q["plays"]
    # opposing defense: EPA per play it allowed to quarterbacks in its other games that season
    allowed = q.merge(t[["event_id", "team", "opp"]], left_on=["event_id", "off"], right_on=["event_id", "team"])
    tot = allowed.groupby(["season", "opp"])[["epa_rel", "run_rel", "plays"]].sum()
    allowed = allowed.join(tot, on=["season", "opp"], rsuffix="_tot")
    allowed["opp_def"] = ((allowed["epa_rel_tot"] + allowed["run_rel_tot"] - allowed["epa_rel"] - allowed["run_rel"])
                          / (allowed["plays_tot"] - allowed["plays"]).clip(lower=1))
    x = allowed.merge(t.drop(columns=["opp"]), on=["event_id", "team", "season"], how="inner")
    x["qs"] = x["season"].astype(str) + "_" + x["passer_id"].astype(str)
    x["ts"] = x["season"].astype(str) + "_" + x["team"]
    x["week2"] = x["week_idx"] ** 2
    main_x = ["home", "away", "opp_def", "week_idx", "week2", "playoffs", "division", "prime", "rematch", "revenge"]
    for c in main_x:
        x[c] = x[c].astype(float)
    tab, e = fe_wls(x, "y", main_x, "qs", "plays", "ts")
    print(f"quarterback-games: {len(x):,}, quarterback-seasons: {x['qs'].nunique():,}")
    print("main effects, EPA per play (quarterback-season fixed effects):")
    print(tab.round(4).to_string())
    res["main"] = tab.round(5).to_dict(orient="index")
    x["e"] = e
    # --- per quarterback-season deltas and persistence
    x["qs_plays"] = x.groupby("qs")["plays"].transform("sum")
    res["persistence"] = {}
    for name, sit, comp in (("playoffs", x["playoffs"] > 0, x["late_reg"] & (x["playoffs"] == 0)),
                            ("division", x["division"] > 0, x["regular"] & (x["division"] == 0)),
                            ("prime time", x["prime"] > 0, x["regular"] & (x["prime"] == 0))):
        z = x[(sit | comp) & (x["qs_plays"] >= 200)].assign(s=sit)
        agg = z.groupby(["qs", "s"]).apply(lambda d: pd.Series({"m": np.average(d["e"], weights=d["plays"]),
                                                                  "w": d["plays"].sum()}), include_groups=False).unstack("s")
        agg = agg.dropna()
        agg = agg[(agg[("w", True)] >= 30) & (agg[("w", False)] >= 100)]
        d = (agg[("m", True)] - agg[("m", False)]).rename("d").reset_index()
        d["season"] = d["qs"].str.split("_").str[0].astype(int)
        d["pid"] = d["qs"].str.split("_", n=1).str[1]
        d = d.sort_values(["pid", "season"])
        d["next"] = d.groupby("pid")["d"].shift(-1)
        pr = d.dropna(subset=["next"])
        r, lo, hi = corr_ci(pr["d"].to_numpy(), pr["next"].to_numpy(), pr["pid"].to_numpy())
        # career split-half: a quarterback's situation seasons split at random into two halves
        cs = []
        for _ in range(200):
            dd = d.assign(h=RNG.integers(0, 2, len(d)))
            m = dd.groupby(["pid", "h"])["d"].mean().unstack("h").dropna()
            if len(m) > 10:
                cs.append(np.cov(m[0], m[1])[0, 1])
        cov = float(np.mean(cs)) if cs else float("nan")
        res["persistence"][name] = {"qb_seasons": int(len(d)), "sd": float(d["d"].std()), "pairs": int(len(pr)),
                                    "r_next": r, "r_lo": lo, "r_hi": hi, "career_split_cov": cov}
        print(f"  {name:10s} qb-seasons={len(d):4d} sd={d['d'].std():.3f}  next time r={r:+.3f} [{lo:+.3f}, {hi:+.3f}] "
              f"pairs={len(pr)}  career split-half cov={cov:+.5f}")
    # --- teams against the closing line (+ = beat the line)
    tl = t[t["line_margin"].notna()].copy()
    tl["res"] = tl["margin"] - tl["line_margin"]
    res["line"] = {}
    print("\nresidual against the closing line, from the flagged team's side (points)")

    def report(name, m):
        r = tl.loc[m, "res"]
        res["line"][name] = {"mean": round(float(r.mean()), 3), "se": round(float(r.std() / np.sqrt(len(r))), 3),
                             "n": int(len(r))}
        print(f"  {name:45s} {r.mean():+.2f} ({r.std() / np.sqrt(len(r)):.2f}) n={len(r)}")
    dog = tl["line_margin"] < 0
    report("underdogs, all games", dog)
    report("underdogs, division games", dog & tl["division"])
    report("underdogs, other regular-season games", dog & tl["regular"] & ~tl["division"])
    report("underdogs, playoffs", dog & tl["playoffs"])
    report("underdogs, prime time", dog & tl["prime"])
    report("revenge (lost the last meeting)", tl["revenge"] & tl["regular"])
    report("home team, playoffs", (tl["home"] > 0) & tl["playoffs"])
    report("home team, regular season", (tl["home"] > 0) & tl["regular"])
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "nfl.json", "w") as f:
        json.dump(res, f, indent=1, default=float)


if __name__ == "__main__":
    main()
