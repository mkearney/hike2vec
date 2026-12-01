"""Fetch and parse NFL preseason games into a scratch directory; write per passer-season preseason dropbacks and EPA.
usage: python preseason.py <scratch dir>"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # the repository
WORK = os.environ.get("WORK", "work")      # scratch inputs: base.pkl, nflverse/, pre/
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ["HIKE2VEC_LEAGUE"] = "nfl"
sys.path.insert(0, ROOT)
import pandas as pd  # noqa: E402

from hike2vec import epa, espn, parse  # noqa: E402

D = Path(sys.argv[1])
(D / "raw").mkdir(parents=True, exist_ok=True)
(D / "proc").mkdir(parents=True, exist_ok=True)
espn.RAW = D / "raw"
parse.RAW = D / "raw"
parse.PROC = D / "proc"

rows = []
for s in range(2008, 2027):
    ev = []
    for w in range(1, 6):
        path = espn.RAW / "scoreboard" / str(s) / f"1-{w:02d}.json.gz"
        try:
            dj = espn.cached_json(espn._week_url(s, 1, w), path, refresh=False)
        except Exception as e:
            print("scoreboard", s, w, e)
            continue
        ev += [r for r in (espn._event_row(e, s, 1, w) for e in dj.get("events", [])) if r]
    ev = [e for e in ev if e["completed"]]

    def one(e):
        try:
            espn.summary(s, e["event_id"])
            return 1
        except Exception as ex:
            print("summary", e["event_id"], ex)
            return 0
    with ThreadPoolExecutor(6) as ex:
        n = sum(ex.map(one, ev))
    try:
        parse.parse_season(s, ev, force=True)
    except Exception as ex:
        print("parse", s, ex)
    print(s, len(ev), "preseason games,", n, "summaries", flush=True)

P = pd.concat([pd.read_parquet(f) for f in sorted((D / "proc").glob("plays_*.parquet"))], ignore_index=True)
G = pd.concat([pd.read_parquet(f) for f in sorted((D / "proc").glob("games_*.parquet"))], ignore_index=True)
P = P[P["off"].notna()].copy()
P = epa.prepare(P, G)
P = epa.add_epa(P, epa.load_model())
o = epa.offense_plays(P)
d = o[(o["kind"] == "pass") & o["passer_id"].notna()]
d = d.merge(G[["event_id", "date"]], on="event_id")
d[["event_id", "season", "date", "passer_id", "epa", "success"]].to_parquet(D / "pre_dropbacks.parquet", index=False)
print(len(G), "games;", len(d), "dropbacks with a passer")
