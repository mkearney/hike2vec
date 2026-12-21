"""Win probability added for every player with a role on a play, not just quarterbacks: each graded NFL play's change
in win probability (measured the way qbwpa.py measures it) handed to the players the play-by-play names. Writes
credits.parquet (one row per player per play) and names.parquet to the folder given (default /tmp/player_wpa).
usage: python research/player_wpa/build.py [OUT]

Roles, and the share of the play's change each one gets:
  qb    qbWPA as on the site (qbwpa.plays), with the quarterbacks' own ratings out of the pregame forecast
  rush  designed runs by anyone but the quarterback, in full
  rec   targets, in full (the passer has the same play, the way Value shares it)
  def   the other side of each play, split among the defenders the text credits, with defenders.py's weights (sacks,
        interceptions, forced fumbles, half for QB hits, a quarter for tackles on failed plays); only plays the
        defense won, and only games whose text names the tacklers
  fg    field goal attempts, to the kicker, from the chance before the snap
  punt  punts, to the punter, from the chance before the snap (the return and coverage count too)
On 4th down, runs and targets are measured from the chance of going for it (qbwpa.fourth_down), like quarterbacks.
Each row also has the play's EPA from the same side, for comparison."""
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from hike2vec import defenders, epa, parse, pipeline, qb, qbwpa  # noqa: E402
from hike2vec.config import FIRST_SEASON, current_season  # noqa: E402
from hike2vec.parse import text_key  # noqa: E402

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/player_wpa")
OUT.mkdir(parents=True, exist_ok=True)
seasons = range(FIRST_SEASON, current_season() + 1)
G, _ = pipeline.load_games(pipeline.refresh(seasons, offline=True), seasons)
lines = pd.read_parquet(pipeline.LINES)
G = G.drop(columns=["home_line", "total_line", "line_provider"]).merge(lines.assign(event_id=lines["event_id"].astype(str)),
                                                                       on="event_id", how="left")
P = epa.add_epa(epa.prepare(parse.load("plays", seasons), G), epa.load_model())
box = parse.load("players", seasons)
box["athlete_id"] = box["athlete_id"].astype(str)
box["team_id"] = box["team_id"].astype(str)
box["event_id"] = box["event_id"].astype(str)
qbp = qb.pregame(qb.qb_games(P, G, box), G, qb.draft_priors())[0]
P = P[P["season"] >= qbwpa.FIRST_SEASON]
Q = qbwpa.plays(P, G, pre=qbwpa.pregame_margins(G) - qbwpa.qb_term(G, qbp))
cols = ["event_id", "i", "kind", "type", "down", "rusher_id", "target_id", "sack", "no_play", "kneel", "spike", "text", "epa"]
Q = Q.merge(P[cols].assign(event_id=P["event_id"].astype(str)), on=["event_id", "i"], how="left", validate="one_to_one")
Q["event_id"] = Q["event_id"].astype(str)
cut = Q["after_kind"].isin(["half_end", "period_end", "gap"])
went = Q["wp_go"].notna() & Q["kind"].isin(["pass", "rush"])
Q["chg"] = np.where(cut, 0.0, Q["wp_after"] - np.where(went, Q["wp_go"], Q["wp"]))
clean = ~Q["no_play"].fillna(False).astype(bool) & ~cut
key = ["event_id", "i", "season"]
rows = []

# quarterbacks: qbWPA as the site has it
a = Q[Q["w"] > 0]
rows.append(pd.DataFrame({**{k: a[k] for k in key}, "team_id": a["off"], "athlete_id": a["qb_id"].astype(str),
                          "role": "qb", "wpa": a["qbwpa"], "epa": a["epa"] * a["w"]}))
# runners: designed runs, but not the quarterback's own (those are qbWPA)
m = clean & (Q["kind"] == "rush") & Q["rusher_id"].notna() & ~Q["kneel"].fillna(False).astype(bool) \
    & ~Q["qb_type"].isin(["run", "aborted"])
a = Q[m]
rows.append(pd.DataFrame({**{k: a[k] for k in key}, "team_id": a["off"], "athlete_id": a["rusher_id"].astype(str),
                          "role": "rush", "wpa": a["chg"], "epa": a["epa"]}))
# receivers: targets
m = clean & (Q["kind"] == "pass") & Q["target_id"].notna() & ~Q["sack"].fillna(False).astype(bool)
a = Q[m]
rows.append(pd.DataFrame({**{k: a[k] for k in key}, "team_id": a["off"], "athlete_id": a["target_id"].astype(str),
                          "role": "rec", "wpa": a["chg"], "epa": a["epa"]}))
# defenders: the other side of each play, split the way defenders.py splits EPA
C = defenders.credits(P, box)
C["event_id"] = C["event_id"].astype(str)
tk = C[C["role"] == "tkl"].groupby(["event_id", "team_id"]).size()
covered = set(tk[tk >= defenders.MIN_TACKLES].index)
C = C[[(e, t) in covered for e, t in zip(C["event_id"], C["team_id"])]]
ch = Q.set_index(["event_id", "i"])
C["dwpa"] = -ch["chg"].reindex(list(zip(C["event_id"], C["i"]))).to_numpy()
C["depa"] = -ch["epa"].reindex(list(zip(C["event_id"], C["i"]))).to_numpy()
C = C[C["dwpa"].notna()]
for val, src in (("wpa", "dwpa"), ("epa", "depa")):
    v = defenders.play_values(C.assign(dval=C[src]))
    C.loc[v.index, val] = v["pts"]
C = C[C[["wpa", "epa"]].notna().any(axis=1)].fillna({"wpa": 0.0, "epa": 0.0})
rows.append(pd.DataFrame({"event_id": C["event_id"], "i": C["i"], "season": C["season"], "team_id": C["team_id"],
                          "athlete_id": C["athlete_id"], "role": "def", "wpa": C["wpa"], "epa": C["epa"]}))
# kickers and punters: the team's player with an attempt in that game's box score, matched by name if there are two
RE_FG = re.compile(r"field goal", re.I)
RE_PUNT = re.compile(r"\bpunts\b", re.I)
spec = Q[(Q["kind"] == "special") & Q["down"].between(1, 4) & ~cut]
for role, rx, stat in (("fg", RE_FG, "fga"), ("punt", RE_PUNT, "punts")):
    s = spec[spec["text"].fillna("").str.contains(rx)]
    k = box[box[stat].fillna(0) > 0][["event_id", "team_id", "athlete_id", "name"]]
    k = k.assign(nk=k["name"].map(text_key))
    s = s.assign(actor=s["text"].str.extract(r"^\s*(?:\([^)]*\)\s*)*([A-Z][\w.'-]+\.?\s?[A-Z][\w'-]+)")[0].map(
        lambda x: text_key(x) if isinstance(x, str) else None))
    j = s.merge(k, left_on=["event_id", "off"], right_on=["event_id", "team_id"], how="inner")
    n = j.groupby(["event_id", "i"])["athlete_id"].transform("size")
    j = j[(n == 1) | (j["nk"] == j["actor"])].drop_duplicates(["event_id", "i"])
    rows.append(pd.DataFrame({**{c: j[c] for c in key}, "team_id": j["off"], "athlete_id": j["athlete_id"], "role": role,
                              "wpa": j["chg"], "epa": j["epa"]}))
    print(f"{role}: {len(j):,} of {len(s):,} plays matched to a player")

R = pd.concat(rows, ignore_index=True)
R["team_id"] = R["team_id"].astype(str)
R.to_parquet(OUT / "credits.parquet", index=False)
# every game each player appears in the box score, flagged when it has a defensive line (a defender's games)
g = box[box["season"] >= qbwpa.FIRST_SEASON].drop_duplicates(["athlete_id", "event_id"])
g = g.assign(defense=g["cats"].fillna("").str.contains("defensive|interceptions"))
g[["athlete_id", "event_id", "season", "team_id", "defense"]].to_parquet(OUT / "games.parquet", index=False)
names = box.sort_values("season").drop_duplicates("athlete_id", keep="last").set_index("athlete_id")["name"]
names.to_frame("name").to_parquet(OUT / "names.parquet")
print(R.groupby("role").agg(rows=("wpa", "size"), players=("athlete_id", "nunique"), wpa=("wpa", "sum")).round(1))
print(f"wrote {OUT}")
