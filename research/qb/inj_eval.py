"""Score the Questionable-QB mixture on historical cases (2016-2025) with the season-ahead linear model."""
import os
import sys
sys.argv = ["qbx.py", os.path.join(os.environ.get("WORK", "work"), "base.pkl"), os.devnull, "none"]
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "qbx.py")).read())
import numpy as np, pandas as pd
NV = os.path.join(os.environ.get("WORK", "work"), "nflverse")
inj = pd.concat([pd.read_parquet(f"{NV}/inj_{y}.parquet") for y in range(2016, 2026)])
inj = inj[(inj["position"] == "QB") & (inj["report_status"] == "Questionable")]
g = pd.read_csv(f"{NV}/games.csv"); g = g[g["season"] >= 2016]
tw = pd.concat([g[["season", "week", "game_type", "home_team", "espn"]].rename(columns={"home_team": "team"}),
                g[["season", "week", "game_type", "away_team", "espn"]].rename(columns={"away_team": "team"})])
tw["game_type"] = np.where(tw["game_type"] == "REG", "REG", "POST")
inj["game_type"] = np.where(inj["game_type"] == "REG", "REG", "POST")
x = inj.merge(tw, on=["season", "week", "game_type", "team"])
x["event_id"] = x["espn"].astype("Int64").astype(str)
pl = pd.read_parquet(f"{NV}/players.parquet").dropna(subset=["gsis_id", "espn_id"])
x["pid"] = x["gsis_id"].map(dict(zip(pl["gsis_id"], pl["espn_id"].astype("Int64").astype(str))))
qq = q_base.merge(G[["event_id", "date"]], on="event_id").sort_values("date")
qq["hist"] = qq.groupby("team")["qb_id"].transform(lambda s_: [list(s_.iloc[max(0, i - 9):i]) for i in range(len(s_))])
x = x.merge(qq[["event_id", "team", "qb_id", "last_qb", "hist", "qb_val", "qb_delta"]].rename(columns={"team": "tid"}), on="event_id")
x = x[x["pid"].notna() & x["qb_id"].notna()]
# the listed QB's own team-game row: the QB's team is the one whose recent starters include that QB
x = x[[p_ in h for p_, h in zip(x["pid"], x["hist"])]].drop_duplicates(["event_id", "pid"])
x["case"] = np.where(x["pid"] == x["last_qb"], "starter questionable",
                     np.where([h[:-1].count(p_) >= 5 for h, p_ in zip(x["hist"], x["pid"])], "regular returning", None))
x = x[x["case"].notna()]
# values for the listed QB and the team's last starter at that game
QUERIES.clear(); QOUT.clear()
for r in x.itertuples():
    QUERIES.setdefault((r.event_id, r.tid), set()).update({r.pid, r.last_qb})
pregame({})
qv = pd.DataFrame(QOUT, columns=["event_id", "tid", "pid", "v", "dl"]).drop_duplicates(["event_id", "tid", "pid"]).set_index(["event_id", "tid", "pid"])
x["v_L"] = [qv.loc[(e, t, p_), "v"] for e, t, p_ in zip(x["event_id"], x["tid"], x["pid"])]
x["d_L"] = [qv.loc[(e, t, p_), "dl"] for e, t, p_ in zip(x["event_id"], x["tid"], x["pid"])]
x["v_F"] = [qv.loc[(e, t, p_), "v"] for e, t, p_ in zip(x["event_id"], x["tid"], x["last_qb"])]
x["d_F"] = [qv.loc[(e, t, p_), "dl"] for e, t, p_ in zip(x["event_id"], x["tid"], x["last_qb"])]
# generic backup for case 1: average pre-game value of the fill-ins who did start when the starter sat
c1 = x[(x["case"] == "starter questionable") & (x["qb_id"] != x["pid"])]
vb, db_ = c1["qb_val"].mean(), c1["qb_delta"].mean()
print(f"cases: {x['case'].value_counts().to_dict()}; generic backup value {vb:+.3f}, delta {db_:+.3f}")
bt = backtest(T0.assign(qbchg=False), lambda t: model.lin_X(t))[0].set_index("event_id")
x = x[x["event_id"].isin(bt.index)]
x["home"] = x["tid"] == x["event_id"].map(G.set_index("event_id")["home_id"])
sgn = np.where(x["home"], 1.0, -1.0)
b = bt.loc[x["event_id"]]
pred_A, cv, cd, sig, mar = b["pred"].to_numpy(), b["c_val"].to_numpy(), b["c_delta"].to_numpy(), b["sigma"].to_numpy(), b["margin"].to_numpy()
def pred_with(v, dlt):   # model margin if this team's QB inputs were (v, dlt) instead of the actual starter's
    return pred_A + sgn * (cv * (v - x["qb_val"].to_numpy()) + cd * (dlt - x["qb_delta"].to_numpy()))
c1m = (x["case"] == "starter questionable").to_numpy()
m_L, m_F = pred_with(x["v_L"].to_numpy(), x["d_L"].to_numpy()), pred_with(x["v_F"].to_numpy(), x["d_F"].to_numpy())
m_B = pred_with(np.full(len(x), vb), np.full(len(x), db_))
cur = np.where(c1m, m_L, m_F)                   # today's rule: listed starter plays; returning regular sits
y = model.outcome(mar)
ll = lambda m: model.log_loss(y, model.prob(m, sig))
for pq, pr in ((0.61, 0.41), (0.75, 0.5)):
    mix = np.where(c1m, pq * m_L + (1 - pq) * m_B, pr * m_L + (1 - pr) * m_F)
    for nm, m_ in (("starter questionable", c1m), ("regular returning", ~c1m), ("all", np.ones(len(x), bool))):
        dd = (ll(mix) - ll(cur))[m_]
        lo, hi = model._boot_ci(dd)
        print(f"p={pq}/{pr} {nm:22s} n={m_.sum():4d}  current {ll(cur)[m_].mean():.4f}  mixed {ll(mix)[m_].mean():.4f}  "
              f"diff {dd.mean():+.4f} [{lo:+.4f},{hi:+.4f}]")
orc = ll(np.where(x["qb_id"] == x["pid"], m_L, np.where(c1m, pred_A, m_F)))
print("hindsight (knowing who started): ", orc.mean().round(4))
