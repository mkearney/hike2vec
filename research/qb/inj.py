"""How often does a team's regular starting QB start when the final injury report lists that QB as Questionable / Doubtful?"""
import os, pickle, sys
import numpy as np, pandas as pd
B = pickle.load(open(os.path.join(os.environ.get("WORK", "work"), "base.pkl"), "rb"))
qbp, G = B["qbp"], B["G"]
NV = os.path.join(os.environ.get("WORK", "work"), "nflverse")
inj = pd.concat([pd.read_parquet(f"{NV}/inj_{y}.parquet") for y in range(2009, 2026)])
inj = inj[(inj["position"] == "QB") & inj["report_status"].notna()]
g = pd.read_csv(f"{NV}/games.csv")
g = g[g["season"] >= 2009]
tw = pd.concat([g[["season", "week", "game_type", "home_team", "espn"]].rename(columns={"home_team": "team"}),
                g[["season", "week", "game_type", "away_team", "espn"]].rename(columns={"away_team": "team"})])
tw["game_type"] = np.where(tw["game_type"] == "REG", "REG", "POST")
inj["game_type"] = np.where(inj["game_type"] == "REG", "REG", "POST")
x = inj.merge(tw, on=["season", "week", "game_type", "team"], how="inner")
x["event_id"] = x["espn"].astype("Int64").astype(str)
pl = pd.read_parquet(f"{NV}/players.parquet").dropna(subset=["gsis_id", "espn_id"])
x["pid"] = x["gsis_id"].map(dict(zip(pl["gsis_id"], pl["espn_id"].astype("Int64").astype(str))))
# team's starter in this game and in its previous game
q = qbp.merge(G[["event_id", "date", "season"]], on="event_id").sort_values("date")
q["prev"] = q.groupby("team")["qb_id"].shift(1)
q["prev_season"] = q.groupby("team")["season"].shift(1)
x = x.merge(q[["event_id", "qb_id", "prev", "prev_season", "season"]].rename(columns={"season": "s2"}), on="event_id")
x = x[x["qb_id"].notna()]
# keep rows where the listed QB plays for this team in this game (the QB's team's event) and was the previous starter
x = x[(x["pid"] == x["prev"]) & (x["prev_season"] == x["s2"])].drop_duplicates(["event_id", "pid"])
x["started"] = x["qb_id"] == x["pid"]
print(x.groupby("report_status")["started"].agg(["size", "mean"]).round(3))
x["era"] = np.where(x["season"] >= 2016, "2016+", "2009-15")
print(x.groupby(["era", "report_status"])["started"].agg(["size", "mean"]).round(3))
print(x[x.report_status=="Questionable"].groupby("practice_status")["started"].agg(["size", "mean"]).round(3))

# regulars coming back: listed QB started >= 5 of the team's 8 starts before the latest one, but not the latest one
q["hist"] = q.groupby("team")["qb_id"].transform(lambda s: [list(s.iloc[max(0, i - 9):i]) for i in range(len(s))])
y = inj.merge(tw, on=["season", "week", "game_type", "team"], how="inner")
y["event_id"] = y["espn"].astype("Int64").astype(str)
y["pid"] = y["gsis_id"].map(dict(zip(pl["gsis_id"], pl["espn_id"].astype("Int64").astype(str))))
y = y.merge(q[["event_id", "qb_id", "prev", "hist", "season"]].rename(columns={"season": "s2"}), on="event_id")
y = y[y["qb_id"].notna() & y["pid"].notna() & (y["pid"] != y["prev"])]
y = y[[h[:-1].count(p) >= 5 if len(h) >= 2 else False for h, p in zip(y["hist"], y["pid"])]].drop_duplicates(["event_id", "pid"])
y["started"] = y["qb_id"] == y["pid"]
y = y[y["season"] >= 2016]
print("\nregular who missed the team's latest game, 2016+:")
print(y.groupby("report_status")["started"].agg(["size", "mean"]).round(3))
