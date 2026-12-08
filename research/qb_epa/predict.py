"""Which QB EPA definition predicts better? First half of each season -> the team's second-half EPA per play and
points per drive, nflverse 2019-2026. usage: python research/qb_epa/predict.py NFLVERSE_DIR"""
import sys

import numpy as np
import pandas as pd

nv = sys.argv[1]
cols = ["season", "season_type", "week", "game_id", "posteam", "id", "epa", "qb_epa", "pass", "rush", "qb_dropback",
        "qb_scramble", "play_type", "drive", "fixed_drive_result", "wp"]
P = pd.concat([pd.read_parquet(f"{nv}/play_by_play_{y}.parquet", columns=cols) for y in range(2019, 2027)])
P = P[(P.season_type == "REG") & P.epa.notna()]
P["half"] = np.where(P.week <= np.where(P.season >= 2021, 9, 8), 1, 2)
pr = P[(P["pass"] == 1) | (P["rush"] == 1)].copy()
pr["isdb"] = pr.qb_dropback == 1
pr["isrun"] = (pr.rush == 1) & (pr.qb_scramble == 0) & (pr.play_type != "no_play")
pr["garbage"] = (pr.wp < 0.1) | (pr.wp > 0.9)
DEFS = {"theirs: dropbacks, runs, penalty snaps (qb_epa)": (lambda d: d.index == d.index, "qb_epa"),
        "dropbacks (epa)": (lambda d: d.isdb, "epa"),
        "dropbacks and runs (epa)": (lambda d: d.isdb | d.isrun, "epa"),
        "dropbacks and runs (qb_epa)": (lambda d: d.isdb | d.isrun, "qb_epa"),
        "all three (epa)": (lambda d: d.index == d.index, "epa"),
        "dropbacks, win prob 10-90 percent": (lambda d: d.isdb & ~d.garbage, "epa")}


def halves(f, col):
    g = pr[f(pr)].groupby(["season", "id", "half"])[col].agg(["size", "sum"]).unstack("half").fillna(0)
    g.columns = [f"{a}{b}" for a, b in g.columns]
    return g


# the team's second half with the QB as its main passer: EPA per play (any player) and points per drive
db = pr[pr.isdb]
main = (db.groupby(["game_id", "posteam", "id"]).size().reset_index(name="n").sort_values("n")
        .drop_duplicates(["game_id", "posteam"], keep="last"))
te = pr.groupby(["game_id", "posteam"]).epa.agg(["sum", "size"]).reset_index()
dr = P[P.drive.notna()].drop_duplicates(["game_id", "posteam", "drive"])
dr = dr.assign(pts=dr.fixed_drive_result.map({"Touchdown": 6.95, "Field goal": 3, "Opp touchdown": -7, "Safety": -2}).fillna(0))
pd_ = dr.groupby(["game_id", "posteam"]).pts.agg(psum="sum", nd="size").reset_index()
gm = main.merge(te, on=["game_id", "posteam"]).merge(pd_, on=["game_id", "posteam"])
gm = gm.merge(P.drop_duplicates("game_id")[["game_id", "season", "half"]], on="game_id")
tg = gm[gm.half == 2].groupby(["season", "id"]).agg(te=("sum", "sum"), tn=("size", "sum"), ps=("psum", "sum"),
                                                    nd=("nd", "sum"), g2=("game_id", "size"))
tg["team_epa2"], tg["ppd2"] = tg.te / tg.tn, tg.ps / tg.nd
base = halves(*DEFS["dropbacks (epa)"])
keep = base[(base.size1 >= 150) & (base.size2 >= 150)].index
print(f"{len(keep)} QB-seasons with 150+ dropbacks in each half")
rows = []
for k, (f, col) in DEFS.items():
    g = halves(f, col).reindex(keep)
    x, y, t = g.sum1 / g.size1, g.sum2 / g.size2, tg.reindex(keep)
    rows.append({"definition": k, "split-half r": round(x.corr(y), 3), "r, team EPA/play": round(x.corr(t.team_epa2), 3),
                 "r, points/drive": round(x.corr(t.ppd2), 3)})
print(pd.DataFrame(rows).to_string(index=False))

# shrinkage and last season: dropbacks and runs vs league average, 250 plays of prior at -0.2, past seasons at 0.6
pr["lg"] = pr.groupby(["season", np.where(pr.isdb, "db", np.where(pr.isrun, "run", "pen"))]).epa.transform("mean")
ours = pr[pr.isdb | pr.isrun].assign(rel=lambda d: d.epa - d.lg).groupby(["id", "season", "half"]).agg(n=("rel", "size"), r=("rel", "sum"))
th = pr.groupby(["id", "season", "half"]).agg(n=("qb_epa", "size"), s=("qb_epa", "sum"))
lgt = pr.groupby("season").qb_epa.mean()
get = lambda tab, k: tab.loc[k] if k in tab.index else pd.Series({c: 0.0 for c in tab.columns})  # noqa: E731
rows = []
for (s, q), t in tg[(tg.g2 >= 4)].iterrows():
    if s < 2020:
        continue
    h1, c1 = get(ours, (q, s, 1)), get(th, (q, s, 1))
    hn = hr = 0.0
    for back in (1, 2):
        for h in (1, 2):
            x = get(ours, (q, s - back, h))
            hn, hr = hn + 0.6 ** back * x.n, hr + 0.6 ** back * x.r
    rows.append(dict(n1=h1.n, theirs=(c1.s / c1.n - lgt[s]) if c1.n else np.nan, raw=h1.r / h1.n if h1.n else np.nan,
                     shrunk=(h1.r - 50) / (h1.n + 250), history=(h1.r + hr - 50) / (h1.n + hn + 250), y=t.team_epa2))
R = pd.DataFrame(rows)
for lbl, sub in (("150+ first-half plays", R[R.n1 >= 150]), ("anyone who played", R[R.n1 >= 1]), ("1-149 plays", R[(R.n1 >= 1) & (R.n1 < 150)])):
    print(lbl, len(sub), {c: round(sub[c].corr(sub.y), 3) for c in ("theirs", "raw", "shrunk", "history")})
