"""Rebuild Unexpected Points' QB EPA table from nflverse and line it up with the site's numbers.
usage: python research/qb_epa/compare.py NFLVERSE_DIR players.json out.csv
NFLVERSE_DIR holds play_by_play_2026.parquet; players.json is the site's published nfl/data/players.json."""
import json
import sys

import pandas as pd

nv, players, out = sys.argv[1:4]
p = pd.read_parquet(f"{nv}/play_by_play_2026.parquet")
p = p[(p.season_type == "REG") & p.epa.notna()]
pr = p[(p["pass"] == 1) | (p["rush"] == 1)]           # their "plays": dropbacks, QB runs, penalty no-plays
up = pr.groupby("id").agg(name=("name", "last"), plays=("qb_epa", "size"), total=("qb_epa", "sum"))
db = p[p.qb_dropback == 1]
up["nv_db"] = db.groupby("id").size()
up["nv_db_epa"] = db.groupby("id").epa.sum()
pen = pr[pr.play_type == "no_play"]
up["pen_plays"], up["pen_epa"] = pen.groupby("id").size(), pen.groupby("id").qb_epa.sum()
up = up[up.plays >= 195].fillna(0)
up["last"] = up.name.str.split(".").str[-1]
ours = pd.DataFrame(json.load(open(players))["players"])
ours = ours[ours.db_n.fillna(0) >= 150].copy()
ours["last"] = ours.name.str.split(" ").str[1:].str.join(" ").str.replace(" Jr.", "")
m = up.merge(ours[["last", "name", "db_n", "db_epa", "db_val"]], on="last", suffixes=("", "_site"))
m = m[m.nv_db > 0]
m["up_epa_per_play"] = m.total / m.plays
m["nv_epa_per_db"] = m.nv_db_epa / m.nv_db
m["site_epa_per_db"] = m.db_epa / m.db_n
m = m.sort_values("up_epa_per_play", ascending=False)
m.round(3).to_csv(out, index=False)
print(m[["name_site", "plays", "up_epa_per_play", "nv_epa_per_db", "site_epa_per_db", "db_val", "pen_epa"]].round(3).to_string(index=False))
print("rank correlation, theirs vs site value:", round(m.up_epa_per_play.corr(m.db_val, method="spearman"), 3))
