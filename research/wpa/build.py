"""Every player-game's credit, one file per season and version, for research/wpa.md.

python research/wpa/build.py OUT [version ...]

Versions: "site" (what hike2vec/wpa.py does), "forecast" (each game starts from its real pregame forecast), and
"schedule" (no opponent adjustment). Two more are for linemen.py: "shared" (a lineman's penalties are mostly split with
the line) and "swapped" (sacks charged to the wrong linemen on purpose). Needs the cached plays and snap counts (scripts/s3_data.sh pull nfl)."""
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from hike2vec import epa, parse, pipeline, qb, swings, winprob, wpa      # noqa: E402
from hike2vec.config import FIRST_SEASON, current_season      # noqa: E402

D = {}


class AsIs:
    """The fitted model with nothing averaged, for the version that keeps each game's own forecast."""
    def __init__(self, model):
        self.predict_proba = model.predict_proba


def forecasts(G: pd.DataFrame) -> pd.Series:
    """Home margin forecast before each game: the backtest's for past seasons, the closing line without one."""
    line = pd.Series(-G["home_line"].astype(float).to_numpy(), index=G["event_id"].astype(str))
    bt = winprob.pregame_margins()
    return bt.combine_first(line.groupby(level=0).first()).fillna(0.0)


def one(job):
    version, s, out = job
    if version == "forecast":
        pre, frame = forecasts(D["G"]), winprob.frame
        swings.Even, winprob.frame = AsIs, lambda p, g, _: frame(p, g, pre)
    if version == "schedule":
        wpa.SCHED = 1e9
    if version == "shared":
        wpa.SHARES["ol_flag"] = wpa.SHARES["flag"]
    if version == "swapped":
        wpa.BEATEN = dict(zip(wpa.BEATEN, reversed(wpa.BEATEN.values())))
    snaps = wpa.snap_counts(s, D["G"])
    S, U = wpa.player_games(D["P"][D["P"]["season"] == s], D["G"], D["box"][D["box"]["season"] == s], snaps, qbs=D["qbs"])
    pickle.dump((S, U, snaps), open(Path(out) / f"{version}_{s}.pkl", "wb"))
    return f"{version} {s}: {len(S)} player games"


def main(out, versions):
    seasons = range(FIRST_SEASON, current_season() + 1)
    G, _ = pipeline.load_games(pipeline.refresh(seasons, offline=True), seasons)
    lines = pd.read_parquet(pipeline.LINES)
    G = G.drop(columns=["home_line"]).merge(lines.assign(event_id=lines["event_id"].astype(str))[["event_id", "home_line"]], on="event_id", how="left")
    P = epa.add_epa(epa.prepare(parse.load("plays", seasons), G), epa.load_model())
    D.update(P=P[P["season"] >= wpa.FIRST_SEASON], G=G, box=parse.load("players", seasons),
             qbs=qb.quarterbacks(P[(P["kind"] == "pass") & P["passer_id"].notna()]))
    Path(out).mkdir(parents=True, exist_ok=True)
    for v in versions:                                # a fresh pool each time, since a version patches its workers
        with ProcessPoolExecutor(4) as ex:            # workers share the plays by forking
            for line in ex.map(one, [(v, s, out) for s in range(wpa.FIRST_SEASON, current_season() + 1)]):
                print(line, flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:] or ["site", "forecast", "schedule"])
