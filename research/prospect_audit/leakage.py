"""Does anything the prospect models see depend on something that happened later?

Everything after a season (box scores, stat pages, plays, ratings, draft picks, and NFL games) is dealt out again at random,
the table is built again, and every input of that season and the ones before it is compared with the real table's. None may
move. That includes the draft right after the season, which is the answer the model is asked for.

usage: HIKE2VEC_LEAGUE=cfb python research/prospect_audit/leakage.py STATE.pkl 2019 [SEASON ...]      (build.py makes the file)

One thing can't be tested this way. ESPN shows only today's height, weight, and position, so past seasons use those."""
import pickle
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from hike2vec import draft, parse, prospects      # noqa: E402
from hike2vec.players import SUM_COLS      # noqa: E402


def deal(d: pd.DataFrame, later, cols, rng) -> pd.DataFrame:
    """The columns' values on the later rows, dealt out again at random. Each column is dealt separately, but a player's id
    and name stay together."""
    d, i = d.copy(), np.flatnonzero(np.asarray(later))
    for c in (c for c in cols if c in d):
        j = rng.permutation(i)
        for x in (["athlete_id", "name"] if c == "athlete_id" and "name" in d else [c]):
            v = d[x].to_numpy().copy()
            v[i] = v[j]
            d[x] = v
    return d


def rebuilt(st: dict, S: int) -> pd.DataFrame:
    """The prospect table with everything after season S dealt out again."""
    rng = np.random.default_rng(S)
    real = {"load": parse.load, "defense": draft.defense, "drafts": draft.drafts, "games": prospects.nfl_games}
    bios = pd.read_parquet(draft.BIOS)
    after = lambda d, c="season": d[c] > S      # noqa: E731
    box = lambda kind, seasons: (lambda d: deal(d, after(d), ["athlete_id", *SUM_COLS], rng))(real["load"](kind, seasons))      # noqa: E731
    page = lambda seasons, **k: (lambda d: deal(d, after(d), ["athlete_id", *prospects.DEF], rng))(real["defense"](seasons, **k))      # noqa: E731
    pick = lambda years, **k: (lambda d: deal(d, after(d, "year"), ["athlete_id", "nfl_id", "overall", "espn_ovr"], rng))(real["drafts"](years, **k))      # noqa: E731
    pro = lambda: (lambda d: deal(d, after(d), ["nfl_id", "g"], rng))(real["games"]())      # noqa: E731
    fake = dict(st, P=deal(st["P"], after(st["P"]), ["epa", "success", "passer_id", "rusher_id", "target_id", "off", "def"], rng),
                finals=deal(st["finals"], after(st["finals"]), ["pts_o", "pts_d", "pass_d", "rush_d"], rng))
    with (patch.object(parse, "load", box), patch.object(draft, "defense", page), patch.object(draft, "drafts", pick),
          patch.object(prospects, "nfl_games", pro), patch.object(draft, "bios", lambda ids, *a, **k: bios[bios["athlete_id"].isin(ids)])):
        return prospects.build_table(fake)


if __name__ == "__main__":
    st = pickle.loads(Path(sys.argv[1]).read_bytes())
    key, F = ["athlete_id", "season"], [*prospects.FEATURES, "eligible"]
    T = st.pop("T").set_index(key)
    for S in map(int, sys.argv[2:]):
        X = rebuilt(st, S).set_index(key)
        a, b = (t[t.index.get_level_values("season") <= S].sort_index() for t in (T, X))
        assert a.index.equals(b.index)
        same = ((a[F].astype(float) - b[F].astype(float)).abs() < 1e-9) | (a[F].isna() & b[F].isna())
        nxt = [t[t.index.get_level_values("season") == S + 1] for t in (T, X)]
        moved = [c for c in F if not np.allclose(np.sort(nxt[0][c].astype(float).fillna(-9)).mean(), np.sort(nxt[1][c].astype(float).fillna(-9)).mean())]
        print(f"{S}: {len(a):,} player-seasons through {S}, {len(F)} inputs. {int(same.all().sum())} match exactly"
              + (f"; moved: {[c for c in F if not same[c].all()]}" if not same.all().all() else "")
              + f". Picks that changed hands after {S}: {int((a['pick_now'].fillna(0) != b['pick_now'].fillna(0)).sum())}. "
              + f"Inputs of {S + 1} that moved, as they should: {len(moved)}", flush=True)
