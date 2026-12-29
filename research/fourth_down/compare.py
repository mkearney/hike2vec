"""Our 4th-down calls next to the nfl4th package's published ones. For research/fourth_down.md.

python research/fourth_down/compare.py PLAYS NFL4TH_RDS GAMES_CSV PBP_DIR

PLAYS is what backtest.py saves. The rest come from the nflverse releases: the pre-computed 4th downs (.rds, needs pyreadr), the
schedule with ESPN's game ids, and play_by_play_YEAR files saved as pbp_YEAR.parquet."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyreadr

plays, rds, games, pbp = sys.argv[1:]
d = pd.read_pickle(plays).assign(event_id=lambda x: x["event_id"].astype(str))
n = pyreadr.read_r(rds)[None]
g = pd.read_csv(games, usecols=["game_id", "espn"]).dropna().assign(event_id=lambda x: x["espn"].astype(int).astype(str))
cols = ["game_id", "play_id", "qtr", "quarter_seconds_remaining", "down", "ydstogo", "yardline_100"]
p = pd.concat([pd.read_parquet(Path(pbp) / f"pbp_{s}.parquet", columns=cols) for s in sorted(d["season"].unique())])
p = p[p["down"] == 4].drop(columns="down")
for x in (p, n):
    x["play_id"] = x["play_id"].astype(int)
p = p.merge(n, on=["game_id", "play_id"]).merge(g[["game_id", "event_id"]], on="game_id")
j = d.merge(p, left_on=["event_id", "q", "togo", "yl100"], right_on=["event_id", "qtr", "ydstogo", "yardline_100"])
j = j[(j["clock"] - j["quarter_seconds_remaining"]).abs() <= 8].drop_duplicates(["event_id", "i"])
j = j[j["boost"].notna() & j["go_boost"].notna()]
a, b = j["boost"], j["go_boost"] / 100
same = (a > 0) == (b > 0)
print(f"{len(j)} plays matched of {len(d)}, correlation {np.corrcoef(a, b)[0, 1]:.3f}, same side {same.mean():.3f}")
print(f"both at 2 points or more: {((a.abs() >= .02) & (b.abs() >= .02)).sum()}, same side {same[(a.abs() >= .02) & (b.abs() >= .02)].mean():.3f}")
print(f"either at 2 points or more: {((a.abs() >= .02) | (b.abs() >= .02)).sum()}, same side {same[(a.abs() >= .02) | (b.abs() >= .02)].mean():.3f}")
