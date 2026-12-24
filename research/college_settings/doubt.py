"""How much doubt about each team should the season simulations draw?

A simulated season makes every team a little better or worse than its rating. This stops the ratings at weeks 1, 4, 7, and 10 of
every season since 2015 and plays out the rest of each season with different amounts of doubt. Then it checks how often FBS
teams' real win totals land inside the simulations' 80 percent band, and scores each total's simulated chance.

usage: HIKE2VEC_LEAGUE=cfb python research/college_settings/doubt.py STATE.pkl
(research/play_grades/build.py makes the file. It takes about five minutes.)"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "play_grades"))
from lib import load      # noqa: E402

from hike2vec import model      # noqa: E402

FROZEN = ["elo_season", "kal", "kal_sd", "play", "exp", "qb_val", "qb_delta", "qb_new"]
SIMS = 3000


def stop_at(games: pd.DataFrame, week: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """A season's games from ``week`` on, with every team's ratings as they were before its first one, and those ratings."""
    x = games[games["wk"] >= week].copy()
    sides = [x[["date", f"{s}_team"] + [f"{s}_{c}" for c in FROZEN]].set_axis(["date", "team"] + FROZEN, axis=1) for s in "ab"]
    then = pd.concat(sides).sort_values("date").drop_duplicates("team").set_index("team")
    for s in "ab":
        x[[f"{s}_{c}" for c in FROZEN]] = then[FROZEN].reindex(x[f"{s}_team"]).to_numpy()
    return x, then


def main(path):
    st = load(path)
    T, sigma = st["T"].drop_duplicates("event_id"), st["meta"]["sigma"]
    T = T[T["margin"].notna()].sort_values("date")
    fbs = {(s, t) for s, m in st["members"].items() for t, v in m.items() if v["level"] == "FBS"}
    del st
    stops = []
    for s in [s for s in range(2015, int(T["season"].max()) + 1) if s != 2020]:            # 2020's schedules fell apart
        m = model.Linear().fit(T[T["season"] < s])
        for week in (1, 4, 7, 10):
            x, then = stop_at(T[(T["season"] == s) & (T["stype"] == 2)], week)
            stops.append((s, x, then, m.predict(x)))
    for share in (0.6, 0.8, 1.0, 1.2):
        rng, score, inside, z = np.random.default_rng(0), [], [], []
        for s, x, then, pred in stops:
            at = {t: i for i, t in enumerate(then.index)}
            h, a = x["a_team"].map(at).to_numpy(), x["b_team"].map(at).to_numpy()
            tau = np.clip(share * then["kal_sd"].to_numpy(float), 2, 7)
            true = rng.normal(size=(SIMS, len(at))) * tau
            noise = np.sqrt(np.maximum(sigma ** 2 - tau[h] ** 2 - tau[a] ** 2, 36))
            won = pred + true[:, h] - true[:, a] + rng.normal(size=(SIMS, len(x))) * noise > 0
            H, A = np.eye(len(at))[h], np.eye(len(at))[a]
            sims, games = won @ H + ~won @ A, (H + A).sum(0).astype(int)
            real = ((x["margin"].to_numpy() > 0) @ H + (x["margin"].to_numpy() < 0) @ A).astype(int)
            for t, i in at.items():
                if (s, t) in fbs and games[i] > 1:
                    p = (np.bincount(sims[:, i].astype(int), minlength=games[i] + 1) + 0.5) / (SIMS + 0.5 * (games[i] + 1))
                    score.append(-np.log(p[real[i]]))
                    inside.append(0.1 < p[:real[i]].sum() + rng.random() * p[real[i]] < 0.9)
                    z.append((real[i] - sims[:, i].mean()) / max(sims[:, i].std(), 0.2))
        print(f"{share:.1f} of the rating's sd: {100 * np.mean(inside):.1f} percent inside the 80 percent band, log score {np.mean(score):.4f}, "
              f"misses {np.std(z):.2f} times the simulated spread ({len(z)} totals)")


if __name__ == "__main__":
    main(sys.argv[1])
