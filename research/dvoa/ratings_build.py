"""Play values, situation baselines and point-in-time DVOA-style ratings from build.py's output.
usage: python research/dvoa/ratings_build.py base.pkl out.pkl"""
import os, sys, pickle, time
os.environ.setdefault("HIKE2VEC_TODAY", "2026-12-08")
os.environ["HIKE2VEC_LEAGUE"] = "nfl"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, HERE)
import numpy as np
import dvoa

d = pickle.load(open(sys.argv[1], "rb"))
o = dvoa.scrimmage(d["P"])
o = o.join(dvoa.situation(o))
o["sv"] = dvoa.success_value(o)
o["sv_raw"] = dvoa.success_value(o, fumble_neutral=False)
t0 = time.time()
o["b_full"] = dvoa.baseline(o, "sv", full=True)
o["b_simple"] = dvoa.baseline(o, "sv", full=False)
o["b_raw"] = dvoa.baseline(o, "sv_raw", full=True)
print(f"baselines {time.time() - t0:.0f}s", flush=True)
o["dv"] = o["sv"] - o["b_full"]
o["dv_nosit"] = o["sv"] - o["b_simple"]
o["dv_raw"] = o["sv_raw"] - o["b_raw"]
o["dv_pass"] = o["dv"].where(o["kind"] == "pass")
o["dv_rush"] = o["dv"].where(o["kind"] == "rush")
lg = o.groupby("season")["sv"].mean()
stats = ["dv", "dv_nosit", "dv_raw", "dv_pass", "dv_rush"]
tg = dvoa.team_games(d["tg"], o, {s: s for s in stats})
snaps, finals = dvoa.snapshots(tg, stats)
# special teams: each team's kicks, summed per game (offense = its kicking units, defense = what its return units allow)
st = dvoa.special_teams(d["P"])
stg = st.groupby(["event_id", "team"])["value"].sum().rename("st").reset_index()
tg = tg.merge(stg, on=["event_id", "team"], how="left")
tg["st"] = tg["st"].fillna(0.0)
s2, f2 = dvoa.snapshots(tg, ["st"], wcol=None)
snaps = snaps.merge(s2.drop(columns="gp"), on=["season", "wk", "team"])
finals = finals.merge(f2.drop(columns="gp"), on=["season", "team"])
# slower-moving versions of the main rating
for hl, tag in ((8.0, "dv8"), (None, "dvall")):
    tg[tag] = tg["dv"]
    s3, f3 = dvoa.snapshots(tg, [tag], half_life=hl)
    snaps = snaps.merge(s3.drop(columns="gp"), on=["season", "wk", "team"])
    finals = finals.merge(f3.drop(columns="gp"), on=["season", "team"])
print("special teams plays", len(st), st.groupby("kind")["value"].agg(["mean", "std", "count"]).round(3).to_dict())
keep = ["event_id", "i", "season", "off", "def", "kind", "down", "togo", "yl100", "sd", "gsec", "epa", "success",
        "sv", "sv_raw", "b_full", "b_simple", "b_raw"]
pickle.dump(dict(o=o[keep], tg=tg, snaps=snaps, finals=finals, lg_sv=lg), open(sys.argv[2], "wb"))
print("plays", len(o), "lg sv", lg.round(3).to_dict())
