"""qbWPA (hike2vec/qbwpa.py) on every NFL play with a down since 2009, from the cached play-by-play and the fitted
models. Writes plays.parquet (one row per play) and names.parquet to the folder given (default /tmp/qbwpa).
usage: python research/qbwpa/build.py [OUT]"""
import os
import sys
from pathlib import Path

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from hike2vec import epa, parse, pipeline, qb, qbwpa  # noqa: E402
from hike2vec.config import FIRST_SEASON, current_season  # noqa: E402

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/qbwpa")
OUT.mkdir(parents=True, exist_ok=True)
seasons = range(FIRST_SEASON, current_season() + 1)
G, _ = pipeline.load_games(pipeline.refresh(seasons, offline=True), seasons)
lines = pd.read_parquet(pipeline.LINES)          # stored closing lines, the pipeline's own (read, not rewritten)
G = G.drop(columns=["home_line", "total_line", "line_provider"]).merge(lines.assign(event_id=lines["event_id"].astype(str)),
                                                                       on="event_id", how="left")
P = epa.add_epa(epa.prepare(parse.load("plays", seasons), G), epa.load_model())
box = parse.load("players", seasons)
qbp = qb.pregame(qb.qb_games(P, G, box), G, qb.draft_priors())[0]   # starters' ratings before each game, as the pipeline
P = P[P["season"] >= qbwpa.FIRST_SEASON]
Q = qbwpa.plays(P, G, pre=qbwpa.pregame_margins(G) - qbwpa.qb_term(G, qbp))   # same quarterback on both sides
g = G.set_index("event_id")
Q["date"] = Q["event_id"].map(g["date"])
Q["abbr"] = Q["event_id"].map(g["home_abbr"]).where(Q["off"] == Q["event_id"].map(g["home_id"]),
                                                    Q["event_id"].map(g["away_abbr"]))
Q["opp"] = Q["event_id"].map(g["away_abbr"]).where(Q["off"] == Q["event_id"].map(g["home_id"]),
                                                   Q["event_id"].map(g["home_abbr"]))
Q = Q.merge(P[["event_id", "i", "down", "togo", "yl100", "text"]], on=["event_id", "i"], how="left")
Q.to_parquet(OUT / "plays.parquet", index=False)
names = box.assign(athlete_id=box["athlete_id"].astype(str)).sort_values("season").drop_duplicates(
    "athlete_id", keep="last").set_index("athlete_id")["name"]
names.to_frame("name").to_parquet(OUT / "names.parquet")
print(f"{len(Q):,} plays, {Q['event_id'].nunique():,} games; wrote {OUT}/plays.parquet")
