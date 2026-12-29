"""Did teams win as often as fourth.py says? For research/fourth_down.md.

python research/fourth_down/backtest.py [PLAYS]

Each season from 2018 to 2025 is priced with a win probability model and rates fitted on earlier seasons only. Writes
artifacts/nfl/fourth_backtest.json for the model card. PLAYS, if given, is where to save every 4th down with its prices, as a
pickle. Needs the cached plays (scripts/s3_data.sh pull nfl). Takes about a minute with four cores.

One thing isn't season-ahead: the expected points model, one of win probability's inputs, is the site's fitted one."""
import json
import multiprocessing as mp
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np      # noqa: E402
import pandas as pd      # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from hike2vec import epa, fourth, model_cards, parse, pipeline, winprob      # noqa: E402
from hike2vec.config import ARTIFACTS, FIRST_SEASON, current_season      # noqa: E402

SEASONS = range(2018, 2026)
F = None


def start(plays):
    global F
    F = plays


def one(s: int) -> pd.DataFrame:
    past = F[(F["season"] < s) & F["won"].notna()]
    model = winprob.Mix(winprob.fit(past), winprob.fit_formula(past))
    rates = fourth.fit(F[F["season"].between(s - fourth.SEASONS, s - 1)])
    d = fourth.choices(F[F["season"] == s]).reset_index(drop=True)
    d = fourth.call(pd.concat([d, fourth.price(d, rates, model, epa.load_model())], axis=1))
    return d.assign(wp=model.predict_proba(d[winprob.INPUTS].to_numpy(float))[:, 1])


def log_loss(y, p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def error(x: pd.Series, games: pd.Series) -> float:
    """The standard error of a mean, with a game's plays counted together."""
    return float(np.sqrt((x - x.mean()).groupby(games).sum().pow(2).sum()) / len(x))


def main():
    seasons = range(FIRST_SEASON, current_season() + 1)
    G, _ = pipeline.load_games(pipeline.refresh(seasons, offline=True), seasons)
    P = epa.add_epa(epa.prepare(parse.load("plays", seasons), G), epa.load_model())
    pre = winprob.pregame_margins()
    P = P[(P["season"] >= winprob.FIRST) & P["event_id"].isin(pre.index)]
    with ProcessPoolExecutor(4, mp_context=mp.get_context("spawn"), initializer=start, initargs=(fourth.snaps(P, G, pre),)) as ex:
        d = pd.concat(list(ex.map(one, SEASONS)), ignore_index=True)
    if len(sys.argv) > 1:
        d.to_pickle(sys.argv[1])
    d["said"] = np.select([d["did"] == "go", d["did"] == "fg"], [d["go"], d["fg"]], d["punt"])
    d = d[d["won"].notna() & d["said"].notna() & d["boost"].notna()].reset_index(drop=True)
    out = {"seasons": [min(SEASONS), max(SEASONS)], "n": len(d), "games": int(d["event_id"].nunique()),
           "log_loss": round(log_loss(d["won"], d["said"]), 4), "log_loss_wp": round(log_loss(d["won"], d["wp"]), 4)}
    b = d.groupby(pd.cut(d["said"], np.linspace(0, 1, 11), include_lowest=True), observed=True).agg(n=("won", "size"), said=("said", "mean"), won=("won", "mean"))
    out["ece"] = round(float((b["n"] * (b["said"] - b["won"]).abs()).sum() / len(d)), 4)
    for k, x in d.groupby("did"):
        out[k] = {"n": len(x), "said": round(float(x["said"].mean()), 4), "won": round(float(x["won"].mean()), 4), "se": round(error(x["won"] - x["said"], x["event_id"]), 4),
                  "log_loss": round(log_loss(x["won"], x["said"]), 4), "log_loss_wp": round(log_loss(x["won"], x["wp"]), 4)}
    print(json.dumps(out, indent=1))
    print(b.round(3))
    d["went"], d["clear"] = d["did"] == "go", np.where(d["boost"] >= fourth.TOSS_UP, "go", np.where(d["boost"] <= -fourth.TOSS_UP, "kick", "toss-up"))
    d["beat"] = d["won"] - d["wp"]
    for (c, w), x in d.groupby(["clear", "went"]):
        print(f"called {c}, {'went' if w else 'kicked'}: {len(x)}, won {100 * x['beat'].mean():+.1f} points more often than before the snap (se {100 * error(x['beat'], x['event_id']):.1f})")
    t = d.groupby("season").agg(went=("went", "mean"))
    t["share_called_go"] = (d["clear"] == "go").groupby(d["season"]).mean()
    t["went_when_called"] = d[d["clear"] == "go"].groupby("season")["went"].mean()
    t["wins_given_up_per_team"] = d.groupby(["season", "off"])["cost"].sum().groupby("season").mean()
    print(t.round(3))
    (ARTIFACTS / "fourth_backtest.json").write_text(json.dumps(out, indent=1) + "\n")
    model_cards.stamp("fourth_backtest")


if __name__ == "__main__":
    main()
