"""The shipped defender rating against box-score counts: how much last season's values, summed over who plays for a
team, add to last season's team defense in explaining this season's. usage: python validate.py plays.pkl credits.parquet base.pkl"""
import os
import sys, pickle
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # the repository
sys.path.insert(0, ROOT)
import numpy as np, pandas as pd
from hike2vec import defenders
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "dgrid.py")).read().split("for tk in")[0].replace("pdv = defenders.pd_value(P)", ""))
for lab, off in (("league-average baseline", None), ("opponent-adjusted", B["finals"])):
    V = defenders.build(P, box, offense=off)
    e, p = score(V)
    print(f"{lab:26s} gain epa_d {e:+.3f} pts_d {p:+.3f} mean {(e + p) / 2:+.4f}  y2y r {stab(V):.2f}", flush=True)
# the box composite on the same covered games, for reference
V["box_pts"] = V["tackles"] + 2 * V["tfl"] + 4 * V["sacks"] + 2 * V["qb_hits"] + 3 * V["pd"] + 5 * V["ints"]
e, p = score(V, "box_pts")
print(f"{'box composite':26s} gain epa_d {e:+.3f} pts_d {p:+.3f} mean {(e + p) / 2:+.4f}  y2y r {stab(V, 'box_pts'):.2f}")
V["sk"] = V["sacks"]
e, p = score(V, "sk")
print(f"{'sacks':26s} gain epa_d {e:+.3f} pts_d {p:+.3f} mean {(e + p) / 2:+.4f}  y2y r {stab(V, 'sk'):.2f}")
