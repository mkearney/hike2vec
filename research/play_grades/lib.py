"""Season-ahead tests on the site's own table (build.py): fit on 2009 to the season before, forecast 2012 to 2025."""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from hike2vec import model  # noqa: E402
from hike2vec.config import FIRST_TRAIN_SEASON  # noqa: E402

SEASONS = range(model.FIRST_TEST_SEASON, 2026)


def load(path: str) -> dict:
    with open(path, "rb") as f:
        return pickle.load(f)


def ahead(T: pd.DataFrame, make) -> pd.DataFrame:
    """Every finished game from 2012 to 2025, forecast by ``make()`` fit on earlier seasons."""
    done = T[T["margin"].notna() & (T["season"] >= FIRST_TRAIN_SEASON)]
    out = []
    for S in SEASONS:
        te = done[done["season"] == S]
        out.append(te[["event_id", "season", "margin", "total", "home_line", "total_line"]].assign(
            pred=make().fit(done[done["season"] < S]).predict(te)))
    return pd.concat(out, ignore_index=True)


def margin_loss(r: pd.DataFrame) -> np.ndarray:
    """Log loss per game, with sigma from earlier seasons' forecasts (model.add_blend)."""
    sig = np.full(len(r), float(model.DEFAULT_SIGMA))
    for S in SEASONS:
        prev = r[r["season"] < S]
        if len(prev) > 500:
            sig[(r["season"] == S).to_numpy()] = model.fit_sigma(prev["pred"], prev["margin"])
    return model.log_loss(model.outcome(r["margin"]), model.prob(r["pred"], sig))


def change(a: np.ndarray, b: np.ndarray, groups, digits: int = 4) -> str:
    """Mean of a minus b, its 95 percent interval from redrawing games, and the seasons where a is lower."""
    d = pd.DataFrame({"d": np.asarray(a) - np.asarray(b), "s": np.asarray(groups)}).dropna()
    lo, hi = model._boot_ci(d["d"].to_numpy())
    by = d.groupby("s")["d"].mean()
    return f"{d['d'].mean():+.{digits}f} [{lo:+.{digits}f}, {hi:+.{digits}f}], lower in {(by < 0).sum()} of {len(by)} seasons"
