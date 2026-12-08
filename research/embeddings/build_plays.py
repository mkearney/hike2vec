"""Cache NFL plays with EPA and success (2009-2025) for the embedding tests. Needs data/nfl/raw (s3_data.sh pull nfl)."""
import os
import sys

os.environ["HIKE2VEC_LEAGUE"] = "nfl"
from hike2vec import epa, parse, pipeline  # noqa: E402

seasons = range(2009, 2026)
events = pipeline.refresh(seasons, offline=True)
G, _ = pipeline.load_games(events, seasons)
P = epa.add_epa(epa.prepare(parse.load("plays", seasons), G), epa.load_model())
out = sys.argv[1] if len(sys.argv) > 1 else "/tmp/emb_plays.pkl"
P.to_pickle(out)
G.to_pickle(out.replace("plays", "games"))
print(P.shape, G.shape, sorted(set(P.columns) - set(parse.load("plays", [2025]).columns)))
