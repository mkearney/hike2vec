"""Tables and checks for qbWPA, from build.py's output: this season's quarterbacks, careers since 2009, this season's
games, how much the sack weight matters, and whether sacks follow the quarterback or the team.
usage: python research/qbwpa/report.py [IN] [OUT]   (defaults /tmp/qbwpa for both)"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from hike2vec import qbwpa  # noqa: E402

IN = Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/qbwpa")
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else IN)
OUT.mkdir(parents=True, exist_ok=True)
Q = pd.read_parquet(IN / "plays.parquet")
names = pd.read_parquet(IN / "names.parquet")["name"]
S = int(Q["season"].max())
COLS = ["games", "plays", "dropbacks", "sacks", "runs", "penalties", "qbwpa_pts", "per_play_pts"]
a = Q[Q["w"] > 0]
team = a.sort_values("date").groupby(["qb_id", "season"])["abbr"].last()


def table(s, extra=()):
    s = s.assign(quarterback=s["qb_id"].map(names))
    return s[["quarterback", *extra, *[c for c in COLS if c in s]]].round(2)


s = qbwpa.summarize(Q, ["qb_id", "season"])
s = s[(s["season"] == S) & (s["plays"] >= 100)].sort_values("qbwpa", ascending=False)
s["team"] = [team.get((q, S)) for q in s["qb_id"]]
table(s, ["team"]).to_csv(OUT / f"qbwpa-{S}.csv", index=False)
c = qbwpa.summarize(Q)
c = c[c["plays"] >= 1000].sort_values("per_play", ascending=False)
c["seasons"] = [f"{a.loc[a['qb_id'] == q, 'season'].min()}-{a.loc[a['qb_id'] == q, 'season'].max()}" for q in c["qb_id"]]
table(c, ["seasons"]).to_csv(OUT / "qbwpa-career.csv", index=False)
g = qbwpa.summarize(Q[Q["season"] == S], ["qb_id", "event_id"])
meta = a.drop_duplicates("event_id").set_index("event_id")
kick = pd.to_datetime(g["event_id"].map(meta["date"]), utc=True).dt.tz_convert("America/New_York")
g = g.assign(date=kick.dt.strftime("%Y-%m-%d"))              # the game's date in Eastern time
first = a[a["season"] == S].drop_duplicates(["qb_id", "event_id"]).set_index(["qb_id", "event_id"])
g["team"] = [first.loc[(q, e), "abbr"] for q, e in zip(g["qb_id"], g["event_id"])]
g["opp"] = [first.loc[(q, e), "opp"] for q, e in zip(g["qb_id"], g["event_id"])]
table(g.sort_values("qbwpa", ascending=False), ["date", "team", "opp"]).to_csv(OUT / f"qbwpa-games-{S}.csv", index=False)
print(f"league average per qualifying play: {100 * a['qbwpa'].mean():.2f} points (this season {100 * a.loc[a['season'] == S, 'qbwpa'].mean():.2f})")
print("mean change by play type (points):", (100 * Q.groupby("qb_type")["dwp"].mean()).round(2).to_dict())

# how much the sack weight matters, and how well a quarterback's rate repeats
db = ["pass", "sack", "sack_fumble", "scramble"]
A = Q[Q["qb_id"].notna()]
base = None
for alpha in (0.5, 0.75, 1.0):
    w = A["qb_type"].map({**qbwpa.WEIGHTS, "sack": alpha, "sack_fumble": alpha})
    x = A[w > 0].assign(v=(w * A["dwp"])[w > 0])
    r = x.groupby(["qb_id", "season"])["v"].agg(["mean", "size"]).reset_index()
    r = r[r["size"] >= 300]
    if base is None:
        base = r.set_index(["qb_id", "season"])["mean"]
    rank = r.set_index(["qb_id", "season"])["mean"].corr(base, method="spearman")
    r["nxt"] = r.groupby("qb_id")["mean"].shift(-1)
    yoy = r[r.groupby("qb_id")["season"].shift(-1) - r["season"] == 1]
    pg = x.groupby(["qb_id", "event_id"])["v"].agg(["sum", "size"]).reset_index()
    ng = pg.groupby("qb_id").size()
    pg = pg[pg["qb_id"].isin(ng[ng >= 60].index)].reset_index(drop=True)
    rng, half = np.random.default_rng(0), []
    for _ in range(100):                                      # games split in half at random
        h = rng.random(len(pg)) < 0.5
        u, v = pg[h].groupby("qb_id")[["sum", "size"]].sum(), pg[~h].groupby("qb_id")[["sum", "size"]].sum()
        half.append(np.corrcoef(u["sum"] / u["size"], v["sum"] / v["size"])[0, 1])
    print(f"sack weight {alpha}: rank correlation with 0.5 = {rank:.3f} (QB seasons, 300+ plays); "
          f"season to season r = {yoy['mean'].corr(yoy['nxt']):.2f} ({len(yoy)} pairs); "
          f"split-half r = {np.mean(half):.2f} ({pg['qb_id'].nunique()} QBs with 60+ games)")

# do sacks follow the quarterback or the team? quarterbacks with 200+ dropbacks in back-to-back seasons
d = A[A["qb_type"].isin(db)].assign(sk=A["qb_type"].isin(["sack", "sack_fumble"]))
qs = d.groupby(["qb_id", "season", "off"])["sk"].agg(["size", "sum"]).reset_index()
qs = qs[qs["size"] >= 200]
tm = d.groupby(["season", "off"])["sk"].agg(["size", "sum"])
rows = []
for r in qs.itertuples():
    for x in qs[(qs["qb_id"] == r.qb_id) & (qs["season"] == r.season + 1)].itertuples():
        if x.off == r.off:
            continue
        t = tm.loc[(r.season, x.off)]                         # the new team's other passers, the season before
        rows.append({"own": r.sum / r.size, "team": t["sum"] / t["size"], "next": x.sum / x.size})
R = pd.DataFrame(rows)
print(f"{len(R)} quarterbacks who changed teams: their new sack rate vs. their old one r = {R['own'].corr(R['next']):.2f}; "
      f"vs. the new team's the season before r = {R['team'].corr(R['next']):.2f}")
print(f"wrote {OUT}/qbwpa-{S}.csv, qbwpa-career.csv, qbwpa-games-{S}.csv")
