"""Run the site's own pipeline on the cached data and save what the other scripts here need: games, plays, ratings, the
prospect table the draft model learns from (college), and the credits behind Defender EPA (NFL).

usage: HIKE2VEC_LEAGUE=cfb python research/prospect_audit/build.py OUT.pkl      (about five minutes; the NFL takes two)"""
import pickle
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from hike2vec import defenders, export, parse, pipeline      # noqa: E402
from hike2vec.config import COLLEGE      # noqa: E402

PLAY = ["event_id", "season", "i", "off", "def", "kind", "sack", "scramble", "complete", "interception", "kneel", "spike", "no_play", "passer",
        "rusher", "passer_id", "rusher_id", "target_id", "epa", "success"]


def save(st):
    out = {k: st[k] for k in ("S_now", "G", "finals", "snap_now", "members")} | {"mode": "publish", "P": st["P"][PLAY]}
    if COLLEGE:
        from hike2vec import prospects
        out["T"] = prospects.build_table(st)
    else:
        seasons = range(defenders.FIRST_SEASON, st["S_now"] + 1)
        P, box = st["P"][st["P"]["season"].isin(seasons)], parse.load("players", seasons)
        box = box.astype({"athlete_id": str, "team_id": str})
        out["credits"] = defenders.credits(P, box, None, st["finals"][["season", "team", "epa_o"]])
        out["pd_value"] = defenders.pd_value(P)
    Path(sys.argv[1]).write_bytes(pickle.dumps(out))


export.publish = save
pipeline.LINES = Path(shutil.copy(pipeline.LINES, tempfile.mkdtemp()))      # the run rewrites this file, so give it a copy
pipeline.run("publish")
