"""Does any input to the game models depend on something that happened later?

Everything from a date on (scores, plays, box scores) is replaced with noise, the site's own pipeline builds its modeling
table again, and every input of every earlier game is compared with the real table's. None may move. Neither may the inputs
of the games on the first scrambled day, since a forecast can't know that day's results.

usage: HIKE2VEC_LEAGUE=nfl python research/model_audit/leakage.py 2023-11-01 [DATE ...]

Needs the downloaded games (scripts/s3_data.sh pull). Each date takes about a minute for the NFL and three for college."""
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from hike2vec import epa, model, parse, pipeline, weather      # noqa: E402
from hike2vec.config import FIRST_SEASON, current_season      # noqa: E402

PLAY = ["epa", "success", "yds", "yl100", "hs_c", "as_c", "ep"]
BOX = ["qbr", "pass_att", "sacked", "rush_att", "rush_yds", "rec_yds", "pass_yds"]
CONTEXT = ["home", "playoff", "wk", "temp", "wind", "rain", "snow", "out", "d_coldshock", "d_heatshock", "wind_pass", "wind_rush"]


class Done(Exception):
    pass


def shuffle(d: pd.DataFrame, cols: list[str], later: set, rng) -> pd.DataFrame:
    """The columns' values after the date, dealt out again at random. Blanks stay where they are."""
    m = d["event_id"].astype(str).isin(later).to_numpy()
    d = d.copy()
    for c in (c for c in cols if c in d):
        v = pd.to_numeric(d[c], errors="coerce").astype(float).to_numpy().copy()
        ok = m & ~np.isnan(v)
        v[ok] = rng.permutation(v[ok])
        d[c] = v
    return d


def table(cut: pd.Timestamp | None = None) -> tuple[pd.DataFrame, set]:
    """The modeling table as pipeline.run builds it, and the games from ``cut`` on, whose results are noise."""
    rng, later, out = np.random.default_rng(1), set(), {}
    refresh, load_games, load, add_epa, attach = pipeline.refresh, pipeline.load_games, parse.load, epa.add_epa, weather.attach

    def games(events, seasons):
        G, up = load_games(events, seasons)
        if cut is not None:
            m = (pd.to_datetime(G["date"], utc=True) >= cut).to_numpy()
            later.update(G.loc[m, "event_id"].astype(str))
            h, a = rng.integers(0, 60, (2, m.sum())).astype(float)
            G.loc[m, "home_pts"], G.loc[m, "away_pts"] = h, np.where(a == h, a + 3, a)
        return G, up

    def tables(kind, seasons):
        d = load(kind, seasons)
        if kind == "players" and later:
            m = d["event_id"].astype(str).isin(later).to_numpy()
            d = shuffle(d, BOX, later, rng)
            d.loc[m, "athlete_id"] = rng.permutation(d.loc[m, "athlete_id"].to_numpy())
        return d

    def finish(T, w):
        out["T"] = attach(T, w)
        raise Done

    with (patch.object(pipeline, "refresh", lambda s, **_: refresh(s, offline=True)), patch.object(pipeline, "load_games", games),
          patch.object(parse, "load", tables), patch.object(epa, "add_epa", lambda P, m: shuffle(add_epa(P, m), PLAY, later, rng)),
          patch.object(weather, "attach", finish), patch.object(pd.DataFrame, "to_parquet", lambda *a, **k: None)):
        try:
            pipeline.run("publish")
        except Done:
            pass
    return out["T"].drop_duplicates("event_id").set_index("event_id"), later


def main(dates):
    pipeline.refresh(range(FIRST_SEASON, current_season() + 1), offline=True)       # parse anything new before nothing can be saved
    real, _ = table()
    cols = [c for c in real if c[:2] in ("a_", "b_") and c[2:] not in ("team", "qb_id")] + [c for c in CONTEXT if c in real]
    kinds = lambda cs: sorted({c[2:] if c[:2] in ("a_", "b_") else c for c in cs})      # noqa: E731  (one per input, not per side)
    for date in dates:
        fake, later = table(pd.Timestamp(date, tz="America/New_York"))
        a, b = real[cols].astype(float), fake[cols].reindex(real.index).astype(float)
        gone = real.index.isin(later)
        day = pd.to_datetime(real["date"], utc=True).dt.tz_convert("America/New_York").dt.date
        first = gone & (day == day[gone].min()).to_numpy()
        before = ~gone & real["margin"].notna().to_numpy()
        same = ((a - b).abs() < 1e-9) | (a.isna() & b.isna())
        print(f"{date}: {before.sum():,} earlier games, {first.sum()} on the first scrambled day, {len(kinds(cols))} inputs")
        for name, m in (("earlier games", before), ("the first day", first)):
            bad = [c for c in cols if not same.loc[m, c].all()]
            print(f"  {name}: {len(kinds(cols)) - len(kinds(bad))} match exactly" + (f"; moved: { {c: round((a - b).loc[m, c].abs().max(), 4) for c in bad} }" if bad else ""))
        print(f"  later games: {len(kinds(c for c in cols if not same.loc[gone & ~first, c].all()))} inputs moved, as they should", flush=True)


if __name__ == "__main__":
    assert model.FIRST_TRAIN_SEASON >= FIRST_SEASON
    main(sys.argv[1:])
