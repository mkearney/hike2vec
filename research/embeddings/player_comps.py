"""Player usage embeddings and comps from public on-field data (one season).

Every snap a player is on the field adds tokens describing that play from his side: personnel group, formation,
pass or run, down, box count, pass rushers, coverage shell, man or zone. Plays he's directly involved in add tokens
for what he did: a carry, a target and how deep, the route, a tackle, a sack, a QB hit, a pass defensed. His listed
position is left out on purpose, so position clusters have to emerge from usage.

Each player's token shares (per snap) are standardized, reduced to 32 dimensions with PCA, and compared by cosine
similarity. That's a count-based stand-in for a learned embedding: no tracking data, no alignment, no who-rushed.

usage: python player_comps.py nflverse_dir season [min_snaps]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

D = Path(sys.argv[1])
S = int(sys.argv[2])
MIN = int(sys.argv[3]) if len(sys.argv) > 3 else 250

pt = pd.read_parquet(D / f"pbp_participation_{S}.parquet")
pb = pd.read_parquet(D / f"play_by_play_{S}.parquet")
pb = pb[pb["season_type"] == "REG"]
ids = [c for c in pb.columns if c.endswith("player_id")]
keep = ["game_id", "play_id", "posteam", "defteam", "play_type", "down", "ydstogo", "yardline_100", "air_yards", "pass", "rush"] + ids
p = pt.merge(pb[keep], left_on=["nflverse_game_id", "play_id"], right_on=["game_id", "play_id"])
p = p[p["play_type"].isin(["pass", "run"]) & p["offense_players"].fillna("").ne("")].reset_index(drop=True)


def bucket(x, edges, labels):
    return pd.cut(pd.to_numeric(x, errors="coerce"), edges, labels=labels).astype(str)


def pers(s: pd.Series, groups: dict) -> pd.Series:
    out = []
    for k, pos in groups.items():
        n = sum(s.fillna("").str.extract(rf"(\d+) {q}\b")[0].astype(float).fillna(0) for q in pos)
        out.append(k + n.astype(int).astype(str))
    return out[0].str.cat(out[1:], sep="")


kind = pd.Series(np.where(p["play_type"] == "pass", "pass", "run"))
down = pd.Series(np.where(p["down"] >= 3, "late", p["down"].fillna(0).astype(int).astype(str)))
ctx_o = pd.DataFrame({
    "pers": "pers_" + pers(p["offense_personnel"], {"R": ["RB", "FB"], "T": ["TE"], "W": ["WR"]}),
    "form": "form_" + p["offense_formation"].fillna("na").replace({"SINGLEBACK": "UNDER CENTER", "I_FORM": "UNDER CENTER",
                                                                    "JUMBO": "UNDER CENTER"}),
    "kind": "o_" + kind, "down": "o_down" + down + "_" + kind,
    "short": np.where(p["ydstogo"] <= 2, "o_short", "o_long"),
    "rz": np.where(p["yardline_100"] <= 20, "o_redzone", "o_field"),
    "box": "o_box" + bucket(p["defenders_in_box"], [-1, 5, 6, 7, 20], ["5-", "6", "7", "8+"]),
})
ctx_d = pd.DataFrame({
    "pers": "dpers_" + pers(p["defense_personnel"], {"L": ["DL", "DE", "DT", "NT"], "B": ["LB", "ILB", "OLB", "MLB"],
                                                      "D": ["DB", "CB", "FS", "SS", "S", "SAF"]}),
    "kind": "d_" + kind, "down": "d_down" + down + "_" + kind,
    "box": "d_box" + bucket(p["defenders_in_box"], [-1, 5, 6, 7, 20], ["5-", "6", "7", "8+"]),
    "rush": "rushers" + bucket(p["number_of_pass_rushers"], [0, 3, 4, 5, 11], ["3-", "4", "5", "6+"]),
    "cov": "cov_" + p["defense_coverage_type"].fillna("na").astype(str),
    "mz": "mz_" + p["defense_man_zone_type"].replace("", "na").fillna("na").astype(str),
})
ctx_d.loc[kind == "run", ["rush", "cov", "mz"]] = "d_runplay"

rows = []
for side, plist, ctx in (("o", "offense_players", ctx_o), ("d", "defense_players", ctx_d)):
    on = p[plist].str.split(";").explode()
    tok = ctx.loc[on.index].copy()
    tok["pid"] = on.to_numpy()
    tok["snap"] = side + "_snap"
    rows.append(tok.melt(id_vars="pid", value_name="tok")[["pid", "tok"]])
# direct involvement
act = {"rusher_player_id": "carry", "receiver_player_id": "target", "passer_player_id": "dropback",
       "sack_player_id": "sack", "qb_hit_1_player_id": "qb_hit", "qb_hit_2_player_id": "qb_hit",
       "solo_tackle_1_player_id": "tackle", "assist_tackle_1_player_id": "tackle", "assist_tackle_2_player_id": "tackle",
       "tackle_with_assist_1_player_id": "tackle", "tackle_for_loss_1_player_id": "tfl",
       "pass_defense_1_player_id": "pass_defensed", "pass_defense_2_player_id": "pass_defensed",
       "interception_player_id": "interception"}
for c, t in act.items():
    m = p[c].notna()
    rows.append(pd.DataFrame({"pid": p.loc[m, c], "tok": t}))
m = p["receiver_player_id"].notna()
rows.append(pd.DataFrame({"pid": p.loc[m, "receiver_player_id"],
                          "tok": "depth" + bucket(p.loc[m, "air_yards"], [-99, -0.5, 9.5, 19.5, 99], ["<0", "0-9", "10-19", "20+"])}))
rows.append(pd.DataFrame({"pid": p.loc[m, "receiver_player_id"], "tok": "route_" + p.loc[m, "route"].replace("", "na").fillna("na")}))
m = p["rusher_player_id"].notna()
rows.append(pd.DataFrame({"pid": p.loc[m, "rusher_player_id"], "tok": "carry_" + np.where(p.loc[m, "yardline_100"] <= 5, "goal", "open")}))
T = pd.concat(rows, ignore_index=True)
C = pd.crosstab(T["pid"], T["tok"])
snaps = C.get("o_snap", 0) + C.get("d_snap", 0)
C = C[snaps >= MIN]
snaps = snaps[snaps >= MIN]
X = C.div(snaps, axis=0)
tm = {}
for plist, tcol in (("offense_players", "posteam"), ("defense_players", "defteam")):
    a = pd.DataFrame({"pid": p[plist].str.split(";").explode(), "team": p[tcol].reindex(p[plist].str.split(";").explode().index)})
    for k, v in a.groupby("pid")["team"].agg(lambda x: x.mode().iat[0]).items():
        tm.setdefault(k, v)

# take out what every player on the same side of the same team shares (the team's scheme), so comps reflect
# how a player is used relative to his teammates rather than which team he plays for
pid = C.index.to_numpy()
team = np.array([tm.get(x, "?") for x in pid])
dside = (C.get("d_snap", 0) > C.get("o_snap", 0)).to_numpy()
ctxcols = [c for c in X if c.split("_")[0] in ("pers", "form", "o", "dpers", "d", "rushers", "cov", "mz")
           and c not in ("o_snap", "d_snap")]
if "--raw" not in sys.argv:
    key = pd.Series(team).str.cat(pd.Series(np.where(dside, "d", "o")))
    X[ctxcols] = X[ctxcols] - X[ctxcols].groupby(key.to_numpy()).transform("mean")

X = (X - X.mean()) / X.std().replace(0, 1)
E = PCA(32, random_state=0).fit_transform(X.to_numpy())
E /= np.linalg.norm(E, axis=1, keepdims=True)
sim = E @ E.T
np.fill_diagonal(sim, -1)

# names and listed positions (most common on-field label), for checking only
nm, ps = {}, {}
for plist, nlist, poslist in (("offense_players", "offense_names", "offense_positions"),
                              ("defense_players", "defense_names", "defense_positions")):
    a = pd.DataFrame({"pid": pt[plist].str.split(";").explode(), "name": pt[nlist].str.split(";").explode(),
                      "pos": pt[poslist].str.split(";").explode()})
    nm.update(a.groupby("pid")["name"].agg(lambda x: x.mode().iat[0]).to_dict())
    for k, v in a.groupby("pid")["pos"].agg(lambda x: x.mode().iat[0]).items():
        ps.setdefault(k, v)
name = np.array([nm.get(x, x) for x in pid])
pos = np.array([ps.get(x, "?") for x in pid])
grp = pd.Series(pos).replace({"C": "OL", "G": "OL", "T": "OL", "OT": "OL", "OG": "OL", "DE": "DL", "DT": "DL", "NT": "DL",
                              "ILB": "LB", "MLB": "LB", "OLB": "LB", "FS": "S", "SS": "S", "SAF": "S", "FB": "RB"}).to_numpy()

nn = np.argsort(-sim, 1)[:, :5]
same = (team[nn] == team[:, None]).mean(1)
side = np.where(np.isin(grp, ["QB", "RB", "WR", "TE", "OL"]), "offense", "defense")
print("share of 5 nearest neighbors on the same team:", pd.Series(same).groupby(side).mean().round(2).to_dict(),
      "(chance is about 1 in 32)")
agree = (grp[nn] == grp[:, None]).mean(1)
print(f"{S}: {len(pid)} players with {MIN}+ snaps, {C.shape[1]} tokens")
print("share of 5 nearest neighbors in the same position group:",
      pd.Series(agree).groupby(grp).mean().round(2).sort_values().to_dict())
best = sim.max(1)
print("most unique (lowest top similarity):", [f"{name[i]} {pos[i]} {best[i]:.2f}" for i in np.argsort(best)[:5]])
print("typical top similarity:", round(float(np.median(best)), 2))
want = [
    "Christian McCaffrey", "Brock Bowers", "Mike Gesicki", "Kyle Juszczyk", "Mo Alie-Cox", "Travis Hunter",
    "Puka Nacua", "Derwin James", "Micah Parsons", "Kyle Hamilton", "Taysom Hill", "Brian Thomas"]
for w in want:
    i = np.where(name == w)[0]
    if not len(i):
        print(f"{w}: under {MIN} snaps or not found")
        continue
    i = i[0]
    print(f"{w} ({pos[i]}, {int(snaps.iloc[i])} snaps):",
          ", ".join(f"{name[j]} {pos[j]} {sim[i, j]:.2f}" for j in nn[i]))
