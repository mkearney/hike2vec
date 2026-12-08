# Research script. Inputs are the parquet files build_plays.py (college) and nfl_build.py (NFL) write to /tmp/bud.
"""NFL: does dropping or down-weighting garbage-time plays make adjusted EPA predict margins better?
Ratings before each week (four-week half-life, as on the site) predict that week's margins, 2010-2026."""
import os, sys
os.environ["HIKE2VEC_LEAGUE"] = "nfl"
sys.path.insert(0, "/home/user/hike2vec")
import numpy as np, pandas as pd
from scipy.stats import norm
from hike2vec import ratings, epa
G = pd.read_parquet("/tmp/bud/nfl_games.parquet"); P = pd.read_parquet("/tmp/bud/nfl_plays.parquet")
G["wk"] = ratings.week_index(G); ratings.STATS = ["epa"]
o = epa.offense_plays(P).copy()
ev = o["event_id"]
hs = o.groupby(ev)["hs_c"].shift().fillna(0); as_ = o.groupby(ev)["as_c"].shift().fillna(0)
m = (hs - as_).abs().to_numpy(); q = o["q"].fillna(1).to_numpy()
left = np.where(q <= 4, (4 - q) * 900 + o["clock"].fillna(0).to_numpy(), 1.0)   # game seconds left
z = m / (13.5 * np.sqrt(np.maximum(left, 30) / 3600))       # lead in standard deviations of what's left
wp_lead = norm.cdf(z)                                         # rough chance the leader wins (ignores the ball)
base_tg = ratings.team_games(G, o)
def tg_weighted(w):
    x = o.assign(w=w, we=w * o.epa)
    a = x.groupby(["event_id", "off"]).agg(sw=("w", "sum"), swe=("we", "sum")).reset_index().rename(columns={"off": "team"})
    a["epa_w"] = a.swe / a.sw.where(a.sw > 0)
    t = base_tg.drop(columns=["epa", "n"]).merge(a[["event_id", "team", "sw", "epa_w"]], on=["event_id", "team"], how="left")
    return t.rename(columns={"epa_w": "epa", "sw": "n"})
cfbd_nfl = ((q == 2) & (m > 28)) | ((q == 3) & (m > 24)) | ((q == 4) & (m > 16))
VAR = {"all plays (site)": np.ones(len(o)),
       "drop leader WP > 95%": np.where(wp_lead > 0.95, 0.0, 1.0),
       "half weight, leader WP > 95%": np.where(wp_lead > 0.95, 0.5, 1.0),
       "drop leader WP > 90%": np.where(wp_lead > 0.90, 0.0, 1.0),
       "drop leader WP > 97.5%": np.where(wp_lead > 0.975, 0.0, 1.0),
       "drop big leads (28 Q2, 24 Q3, 16 Q4)": np.where(cfbd_nfl, 0.0, 1.0)}
for k, w in VAR.items():
    print(f"{k:40s} share removed or down-weighted {np.mean(w < 1):.1%}")
rows = []
for name, w in VAR.items():
    TG = tg_weighted(w)
    for s in range(2009, 2027):
        tg = TG[TG.season == s]; teams = sorted(set(tg.team) | set(tg.opp))
        for wk in sorted(tg.wk.unique()):
            if wk < 3: continue
            past = tg[tg.wk < wk]
            r = ratings.solve(past, teams, ratings.decay(past.wk, wk)).set_index("team")
            for x in G[(G.season == s) & (G.wk == wk) & G.home_pts.notna()].itertuples():
                h, a = r.loc[x.home_id], r.loc[x.away_id]
                rows.append(dict(var=name, season=s, wk=wk, home=0 if x.neutral else 1,
                                 d=(h.epa_o + a.epa_d) - (a.epa_o + h.epa_d), margin=x.home_pts - x.away_pts))
    print(name, "done", flush=True)
pd.DataFrame(rows).to_parquet("/tmp/bud/bt.parquet")
