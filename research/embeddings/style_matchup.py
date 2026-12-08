"""Do team style vectors improve the NFL forecast, on their own or through matchups?

Each team gets a season-to-date style vector before every game: the same tendencies as hike2vec/style.py (pass rate
over expected, deep share, shotgun, no huddle, edge runs, scrambles, sacks, hits, explosives, takeaways, success
rates), offense and defense, shrunk toward the team's own rates from last season. Rates are centered and scaled
across the league within each week, using only games already played.

A ridge regression then predicts what the stored blend missed (final margin minus blend margin), fit season-ahead
on earlier backtest seasons. Three feature sets: style main effects, offense-vs-defense matchup products, and both.

With a third argument, the folder of nflverse participation files (pbp_participation_<season>.parquet), the
vectors also get charting tendencies from who was on the field: personnel groups, under-center snaps, box counts,
blitz rate, nickel and dime use, and pressure rate. That data starts in 2016, so the test trains from 2016.

usage: python style_matchup.py /tmp/emb_plays.pkl /tmp/emb_games.pkl [participation_dir]
"""
import sys

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.linear_model import RidgeCV

sys.path.insert(0, ".")
from hike2vec.style import _neutral, expected_pass  # noqa: E402

P = pd.read_pickle(sys.argv[1])
G = pd.read_pickle(sys.argv[2])
B = pd.read_pickle("artifacts/nfl/backtest.pkl")
K = 150.0  # plays of prior weight on last season's rate

s = P[P["kind"].isin(["pass", "rush"]) & P["down"].between(1, 4) & ~P["no_play"] & ~P["kneel"] & ~P["spike"]].copy()
s["xpass"] = expected_pass(s)
s["neutral"] = _neutral(s).astype(float)
s["is_pass"] = (s["kind"] == "pass").astype(float)
s["is_run"] = 1 - s["is_pass"]
s["one"] = 1.0
s["deep_n"] = s["deep"].astype("float").fillna(0) * s["is_pass"]
s["deep_d"] = s["deep"].notna().astype(float) * s["is_pass"]
s["out_n"] = s["run_dir"].str.contains("end|tackle", na=False).astype(float) * s["is_run"]
s["out_d"] = s["run_dir"].notna().astype(float) * s["is_run"]
s["proe_n"] = (s["is_pass"] - s["xpass"]) * s["neutral"]
s["hit"] = s["text"].str.contains(r"\[", regex=True).astype(float) * s["is_pass"]
s["expl"] = (s["yds"].fillna(0) >= 20).astype(float)
s["take"] = (s["interception"] | s["fumble_lost"]).astype(float)
s["psr"] = s["success"].astype(float) * s["is_pass"]
s["rsr"] = s["success"].astype(float) * s["is_run"]
for c in ("shotgun", "no_huddle", "scramble", "sack"):
    s[c] = s[c].astype(float)
s["scr"] = s["scramble"] * s["is_pass"]
s["sk"] = s["sack"] * s["is_pass"]

# feature: (numerator, denominator)
FEAT = {"proe": ("proe_n", "neutral"), "deep": ("deep_n", "deep_d"), "shotgun": ("shotgun", "one"),
        "no_huddle": ("no_huddle", "one"), "outside": ("out_n", "out_d"), "scramble": ("scr", "is_pass"),
        "sack": ("sk", "is_pass"), "hits": ("hit", "is_pass"), "explosive": ("expl", "one"),
        "takeaway": ("take", "one"), "pass_sr": ("psr", "is_pass"), "rush_sr": ("rsr", "is_run")}
OFF = ["proe", "deep", "shotgun", "no_huddle", "outside", "scramble", "sack", "explosive", "pass_sr", "rush_sr"]
DEF = ["proe", "deep", "sack", "hits", "takeaway", "explosive", "pass_sr", "rush_sr", "scramble", "outside"]
cols = sorted({c for nd in FEAT.values() for c in nd})

g = G[["event_id", "date", "season", "week", "stype", "home_id", "away_id"]].copy()
g["date"] = pd.to_datetime(g["date"], utc=True)
TG = {side: s.groupby(["event_id", side])[cols].sum().reset_index().rename(columns={side: "team"}) for side in ("off", "def")}
PART = len(sys.argv) > 3
if PART:
    from pathlib import Path
    xw = pd.read_csv("data/nfl/raw/nflverse/games.csv", usecols=["game_id", "espn", "home_team", "away_team"]).dropna()
    xw["event_id"] = xw["espn"].astype(int).astype(str)
    xw = xw.merge(g[["event_id", "home_id", "away_id"]], on="event_id")
    pt = pd.concat([pd.read_parquet(p) for p in sorted(Path(sys.argv[3]).glob("pbp_participation_*.parquet"))])
    pt = pt.merge(xw, left_on="nflverse_game_id", right_on="game_id")
    pt = pt[pt["offense_personnel"].fillna("").str.contains("WR|TE") & ~pt["offense_personnel"].fillna("").str.contains(r"\b[KP]\b")]

    def cnt(col, pos):
        return sum(pt[col].fillna("").str.extract(rf"(\d+) {p}\b")[0].astype(float).fillna(0) for p in pos)
    has = pt["offense_personnel"].notna().astype(float)
    rb, te, wr = cnt("offense_personnel", ["RB", "FB"]), cnt("offense_personnel", ["TE"]), cnt("offense_personnel", ["WR"])
    db = cnt("defense_personnel", ["DB", "CB", "FS", "SS", "S", "SAF"])
    rush = pd.to_numeric(pt["number_of_pass_rushers"], errors="coerce")
    drop = (rush > 0).astype(float)
    box = pd.to_numeric(pt["defenders_in_box"], errors="coerce")
    form = pt["offense_formation"].fillna("")
    x = pd.DataFrame({
        "p_has": has, "p_11": (rb.eq(1) & te.eq(1) & wr.eq(3)).astype(float),
        "p_heavy": (rb + te >= 3).astype(float), "p_empty": rb.eq(0).astype(float),
        "p_form": form.ne("").astype(float), "p_uc": form.isin(["SINGLEBACK", "I_FORM", "JUMBO", "UNDER CENTER"]).astype(float),
        "p_boxd": box.notna().astype(float), "p_box": box.fillna(0), "p_drop": drop, "p_blitz": (rush >= 5).astype(float) * drop,
        "p_dbd": db.gt(0).astype(float), "p_nickel": db.ge(5).astype(float), "p_dime": db.ge(6).astype(float),
        "p_pres": pt["was_pressure"].fillna(False).astype(bool).astype(float) * drop,
        "p_presd": pt["was_pressure"].notna().astype(float) * drop})
    x["event_id"] = pt["event_id"].to_numpy()
    home = (pt["possession_team"] == pt["home_team"]).to_numpy()
    x["off"] = np.where(home, pt["home_id"], pt["away_id"])
    x["def"] = np.where(home, pt["away_id"], pt["home_id"])
    pc = [c for c in x if c.startswith("p_")]
    for side in ("off", "def"):
        TG[side] = TG[side].merge(x.groupby(["event_id", side])[pc].sum().reset_index().rename(columns={side: "team"}),
                                  on=["event_id", "team"], how="left").fillna(0)
    cols += pc
    FEAT.update({"pers11": ("p_11", "p_has"), "heavy": ("p_heavy", "p_has"), "empty": ("p_empty", "p_has"),
                 "under_center": ("p_uc", "p_form"), "box": ("p_box", "p_boxd"), "blitz": ("p_blitz", "p_drop"),
                 "nickel": ("p_nickel", "p_dbd"), "dime": ("p_dime", "p_dbd"), "pressure": ("p_pres", "p_presd")})
    OFF += ["pers11", "heavy", "empty", "under_center", "box", "pressure"]
    DEF += ["pers11", "heavy", "box", "blitz", "nickel", "dime", "pressure"]


def side_rates(team_col: str, feats: list[str]) -> pd.DataFrame:
    """Season-to-date rates before each game for every team, shrunk toward last season's rate."""
    tg = TG[team_col]
    tg = tg.merge(g[["event_id", "date", "season"]], on="event_id").sort_values("date")
    season_tot = tg.groupby(["season", "team"])[cols].sum()
    lg = tg.groupby("season")[cols].sum()
    out = tg[["event_id", "team", "season", "date"]].copy()
    cum = tg.groupby(["season", "team"])[cols].cumsum() - tg[cols]          # before this game
    for f in feats:
        n, d = FEAT[f]
        lg_rate = (lg[n] / lg[d]).rename("lg")
        last = season_tot[[n, d]].reset_index()
        last["season"] += 1
        last = last.merge(lg_rate.rename_axis("s0").reset_index().assign(season=lambda x: x.s0 + 1), on="season", how="left")
        last["prior"] = (last[n] + K * last["lg"]) / (last[d] + K)         # last season, shrunk to its league mean
        pr = tg[["season", "team"]].merge(last[["season", "team", "prior"]], on=["season", "team"], how="left")["prior"]
        pr = pr.fillna(tg["season"].map(lg_rate.shift(1))).fillna(tg["season"].map(lg_rate)).to_numpy()
        out[f] = (cum[n].to_numpy() + K * pr) / (cum[d].to_numpy() + K)
    return out


def zscore(df: pd.DataFrame, feats: list[str]) -> pd.DataFrame:
    """Center and scale each rate across teams playing that season-week (only uses games already played)."""
    df = df.merge(g[["event_id", "week", "stype"]], on="event_id")
    key = [df["season"], df["stype"], df["week"]]
    for f in feats:
        mu = df.groupby(key)[f].transform("mean")
        sd = df.groupby(key)[f].transform("std")
        df[f] = ((df[f] - mu) / sd).fillna(0).clip(-4, 4)
    return df


O = zscore(side_rates("off", OFF), OFF).set_index(["event_id", "team"])[OFF].add_prefix("o_")
D = zscore(side_rates("def", DEF), DEF).set_index(["event_id", "team"])[DEF].add_prefix("d_")
ST = O.join(D, how="outer").fillna(0)

b = B.merge(g[["event_id", "home_id", "away_id"]], on="event_id")
A = ST.reindex(pd.MultiIndex.from_arrays([b["event_id"], b["home_id"]])).fillna(0).to_numpy()
Bv = ST.reindex(pd.MultiIndex.from_arrays([b["event_id"], b["away_id"]])).fillna(0).to_numpy()
no, nd = len(OFF), len(DEF)
main = A - Bv                                                       # home minus away, every style feature
inter = np.stack([A[:, i] * Bv[:, no + j] - Bv[:, i] * A[:, no + j] for i in range(no) for j in range(nd)], 1)
X = {"main effects": main, "matchups": inter, "both": np.hstack([main, inter])}

y = (b["margin"] > 0).astype(float).to_numpy()
tie = b["margin"].eq(0).to_numpy()
resid = (b["margin"] - b["blend"]).to_numpy()


def ll(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


base = ll(norm.cdf(b["blend"] / b["sigma"]))
rng = np.random.default_rng(0)
first = 2018 if PART else 2015
lo = 2016 if PART else 0
mask = (b["season"] >= first).to_numpy() & ~tie
print(f"games scored: {mask.sum()} ({first}-2025), base log loss {base[mask].mean():.4f}")
for name, x in X.items():
    adj = np.zeros(len(b))
    alphas = []
    for se in range(first, 2026):
        tr = ((b["season"] < se) & (b["season"] >= lo)).to_numpy()
        te = (b["season"] == se).to_numpy()
        m = RidgeCV(alphas=np.logspace(0, 5, 21)).fit(x[tr], resid[tr])
        adj[te] = m.predict(x[te])
        alphas.append(m.alpha_)
    print(name, "alphas", [int(a) for a in alphas])
    new = ll(norm.cdf((b["blend"] + adj) / b["sigma"]))
    d = (new - base)[mask]
    bs = [rng.choice(d, len(d)).mean() for _ in range(2000)]
    by = pd.Series(new - base)[mask].groupby(b["season"][mask]).mean()
    print(f"{name:13s} {d.mean():+.4f}  95% CI {np.percentile(bs, 2.5):+.4f} to {np.percentile(bs, 97.5):+.4f}  "
          f"seasons better {(by < 0).sum()} of {len(by)}  sd of adjustment {adj[mask].std():.2f} pts  "
          f"median alpha {np.median(alphas):.0f}")

# how much does style alone explain of the blend's misses, in-sample (an upper bound)
for name, x in X.items():
    m = RidgeCV(alphas=np.logspace(0, 5, 21)).fit(x, resid)
    print(f"in-sample R2 of residual on {name}: {m.score(x, resid):.4f}")
