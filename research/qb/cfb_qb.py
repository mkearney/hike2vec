"""College: do the NFL quarterback changes (designed runs, Total QBR blend, 12-start baseline) help the linear model?
Season-ahead backtest 2012-2025, same rules as model.backtest."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # the repository
WORK = os.environ.get("WORK", "work")      # scratch inputs: base.pkl, nflverse/, pre/

os.environ["HIKE2VEC_LEAGUE"] = "cfb"
os.environ.setdefault("HIKE2VEC_TODAY", "2026-12-01")
sys.path.insert(0, ROOT)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from hike2vec import epa, features, geo, model, parse, pipeline, qb, ratings  # noqa: E402

seasons = range(2008, 2027)
events = pipeline.refresh(seasons, offline=True)
G, up = pipeline.load_games(events, seasons)
lines = pd.read_parquet(pipeline.LINES)
G = G.drop(columns=["home_line", "total_line", "line_provider"]).merge(lines, on="event_id", how="left")
prior = pipeline.level_prior(pipeline.MEMBERS)
geo.set_college_homes(pd.concat([G, up], ignore_index=True))
P = parse.load("plays", seasons)
P = epa.prepare(P, G)
P = epa.add_epa(P, epa.load_model())
tg = ratings.team_games(G, P)
snaps, finals = ratings.snapshots(tg)
elo_pre, _ = ratings.elo(G, prior)
kal_pre, _ = ratings.kalman(G, prior=prior)
box = parse.load("players", seasons)
qq = box[box["pass_att"].fillna(0) >= 10]
print(f"{len(G)} games; box-score QBR on {qq['qbr'].notna().mean():.3f} of passers with 10+ attempts", flush=True)


def lean_backtest(T):
    out = []
    for S in range(2012, 2026):
        tr = T[(T["season"] >= 2009) & (T["season"] < S) & T["margin"].notna()]
        te = T[(T["season"] == S) & T["margin"].notna()]
        m = model.Linear().fit(tr)
        out.append(pd.DataFrame({"season": S, "margin": te["margin"].to_numpy(), "pred": m.predict(te)}))
    bt = pd.concat(out, ignore_index=True)
    bt["sigma"] = model.DEFAULT_SIGMA
    for S in sorted(bt["season"].unique()):
        prev = bt[bt["season"] < S]
        if len(prev) > 500:
            bt.loc[bt["season"] == S, "sigma"] = model.fit_sigma(prev["pred"], prev["margin"])
    bt["ll"] = model.log_loss(model.outcome(bt["margin"]), model.prob(bt["pred"], bt["sigma"]))
    return bt


VARIANTS = {
    "current (EPA on dropbacks, 8-start baseline)": dict(RUNS=False, W_QBR=0.0, BASELINE_GAMES=8, BASE_DECAY=0.8),
    "+ designed runs": dict(RUNS=True, W_QBR=0.0, BASELINE_GAMES=8, BASE_DECAY=0.8),
    "+ QBR half": dict(RUNS=False, W_QBR=0.5, BASELINE_GAMES=8, BASE_DECAY=0.8),
    "+ 12-start baseline": dict(RUNS=False, W_QBR=0.0, BASELINE_GAMES=12, BASE_DECAY=0.85),
    "all three (the NFL change)": dict(RUNS=True, W_QBR=0.5, BASELINE_GAMES=12, BASE_DECAY=0.85),
    "runs + QBR": dict(RUNS=True, W_QBR=0.5, BASELINE_GAMES=8, BASE_DECAY=0.8),
}
base = None
for name, v in VARIANTS.items():
    for k, x in v.items():
        setattr(qb, k, x)
    qg = qb.qb_games(P, G, box)
    qbp, _, _ = qb.pregame(qg, G, qb.draft_priors())
    sides = features.side_frame(G, snaps, finals, elo_pre, kal_pre, qbp)
    T = features.game_table(G, sides)
    bt = lean_backtest(T)
    if base is None:
        base = bt
    d = (bt["ll"] - base["ll"]).to_numpy()
    lo, hi = model._boot_ci(d)
    s = pd.Series(d).groupby(bt["season"].to_numpy()).mean()
    print(f"{name:46s} n={len(bt)} ll {bt['ll'].mean():.4f}  vs current {d.mean():+.4f} [{lo:+.4f}, {hi:+.4f}]  "
          f"seasons better {(s < 0).sum()}/{len(s)}", flush=True)
