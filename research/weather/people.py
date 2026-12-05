"""Do quarterbacks or teams have their own weather effects? Split-half reliability of each quarterback's bad-weather
drop in EPA per dropback, and of each team's bad-weather results beyond the site's season-ahead forecast."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pickle  # noqa: E402

import common as exp  # noqa: E402


def quarterbacks():
    import numpy as np, pandas as pd
    from hike2vec import weather
    from hike2vec.config import LEAGUE
    d = pickle.load(open(f"{exp.OUT}/T_{LEAGUE}.pkl", "rb"))
    qg = d["qg"].copy()
    wx = pd.read_parquet(weather.TABLE)
    qg["event_id"] = qg["event_id"].astype(str)
    q = qg.merge(wx, on="event_id", how="left")
    q = q[q["db"] >= 15].copy()
    q["v"] = q["epa_rel"] / q["db"]
    flag = lambda c: q[c].astype("boolean").fillna(False).astype(bool)  # noqa: E731  (games with no row are False)
    out = ~flag("indoor")
    wet = flag("rain") | flag("snow")
    defs = {
        "cold (<35F)": out & (q["temp"] < 35),
        "wind (15+ mph)": out & (q["wind"] >= 15),
        "rain or snow": out & wet,
        "any bad": out & ((q["temp"] < 35) | (q["wind"] >= 15) | wet),
        "outdoors": out,
    }
    rng = np.random.default_rng(1)
    print(f"{len(q)} QB games; league-wide mean EPA/db rel by condition:")
    for name, m in defs.items():
        diff = q.loc[m, "v"].mean() - q.loc[~m, "v"].mean()
        # per QB: mean in condition minus mean otherwise; split condition games randomly in half
        rs = []
        for rep in range(20):
            q["half"] = rng.integers(0, 2, len(q))
            a = []
            for pid, x in q.groupby("passer_id"):
                mm = m[x.index]
                if mm.sum() < 8 or (~mm).sum() < 16:
                    continue
                base = x.loc[~mm, "v"].mean()
                h0 = x.loc[mm & (x["half"] == 0), "v"]
                h1 = x.loc[mm & (x["half"] == 1), "v"]
                if len(h0) >= 3 and len(h1) >= 3:
                    # each half's drop against the QB's other games split the same way, so the halves share no games
                    b0 = x.loc[~mm & (x["half"] == 0), "v"].mean()
                    b1 = x.loc[~mm & (x["half"] == 1), "v"].mean()
                    a.append((h0.mean() - b0, h1.mean() - b1))
            a = np.array(a)
            if len(a) < 5:
                break
            rs.append(np.corrcoef(a[:, 0], a[:, 1])[0, 1])
        if not rs:
            print(f"  {name:16s} games {int(m.sum()):5d}  league diff {diff:+.3f}  QBs {len(a):3d}  too few for a split-half test")
            continue
        print(f"  {name:16s} games {int(m.sum()):5d}  league diff {diff:+.3f}  QBs {len(a):3d}  split-half r {np.mean(rs):+.3f} (sd {np.std(rs):.3f})")


def teams():
    import numpy as np, pandas as pd
    from hike2vec import weather, model
    from hike2vec.config import ARTIFACTS, LEAGUE
    bt = pd.read_pickle(ARTIFACTS / "backtest.pkl")
    bt["event_id"] = bt["event_id"].astype(str)
    wx = pd.read_parquet(weather.TABLE)
    x = bt.merge(wx, on="event_id", how="left")
    x["res"] = x["margin"] - x["blend"]
    # with the shipped college weather inputs in the forecast (shipped.py, forecast-sized errors), when available
    sp = f"{exp.OUT}/shipped_{LEAGUE}.pkl"
    if os.environ.get("WX_SHIPPED") and os.path.exists(sp):
        r = pd.read_pickle(sp).set_index("event_id")
        x = x[x["event_id"].isin(r.index)].copy()
        x["res"] = x["res"] - (1 - x["w_net"]) * (x["event_id"].map(r["lin1f"]) - x["event_id"].map(r["lin0"]))
        print("residuals against the forecast with the shipped weather inputs")
    rows = []
    for s, team, sgn in (("a", "a_team", 1), ("b", "b_team", -1)):
        rows.append(pd.DataFrame({"season": x["season"], "team": x[team], "res": sgn * x["res"], "indoor": x["indoor"],
                                  "temp": x["temp"], "wind": x["wind"], "rain": x["rain"], "snow": x["snow"],
                                  "home": sgn > 0}))
    tg = pd.concat(rows, ignore_index=True)
    # each team-season's home and road results apart: a team's own home edge or a bad season isn't a weather effect
    tg["res"] = tg["res"] - tg.groupby(["team", "season", "home"])["res"].transform("mean")
    flag = lambda c: tg[c].astype("boolean").fillna(False).astype(bool)  # noqa: E731
    out = ~flag("indoor")
    wet = flag("rain") | flag("snow")
    conds = {"cold (<35F)": out & (tg["temp"] < 35),
             "wind (15+ mph)": out & (tg["wind"] >= 15),
             "rain or snow": out & wet,
             "any bad": out & ((tg["temp"] < 35) | (tg["wind"] >= 15) | wet),
             "outdoors": out}
    rng = np.random.default_rng(2)
    print(LEAGUE, len(x), "games")
    for name, m in conds.items():
        tg["m"] = m
        rs = []
        for rep in range(30):
            tg["half"] = rng.integers(0, 2, len(tg))
            a = []
            for t, d in tg.groupby("team"):
                cur = []
                for h in (0, 1):
                    dd = d[d["half"] == h]
                    if dd["m"].sum() < 4 or (~dd["m"]).sum() < 4:
                        break
                    cur.append(dd.loc[dd["m"], "res"].mean() - dd.loc[~dd["m"], "res"].mean())
                if len(cur) == 2:
                    a.append(cur)
            a = np.array(a)
            rs.append(np.corrcoef(a[:, 0], a[:, 1])[0, 1])
        # season to next season
        ts = tg.groupby(["team", "season"]).apply(lambda d: pd.Series({"k": d["m"].sum(), "eff": d.loc[d["m"], "res"].mean() - d.loc[~d["m"], "res"].mean()}), include_groups=False).reset_index()
        ts = ts[ts["k"] >= 2]
        nxt = ts.merge(ts.assign(season=ts["season"] - 1), on=["team", "season"], suffixes=("", "_next"))
        r_next = np.corrcoef(nxt["eff"], nxt["eff_next"])[0, 1] if len(nxt) > 10 else np.nan
        print(f"  {name:15s} team-games {int(m.sum()):6d}  mean residual {tg.loc[m, 'res'].mean():+.2f}  "
              f"teams {len(a):3d}  split-half r {np.mean(rs):+.3f} (sd {np.std(rs):.3f})  next-season r {r_next:+.3f} (n {len(nxt)})")


if __name__ == "__main__":
    quarterbacks()
    teams()
