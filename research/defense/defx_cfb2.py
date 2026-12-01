"""College follow-ups: coverage filter, and a version using only departures known before the season."""
import os
import sys
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "defx_cfb.py")).read()
exec(src.split('print("\\n--- returning production')[0])

cnt = DF.groupby(["season", "team_id"]).size()
good = set(cnt[cnt >= 25].index)


def filt(r):
    ok = [(s, t) in good and (s - 1, t) in good for s, t in zip(r["season"], r["team"])]
    return r[ok]


rd = returning(DF, "prod", "defense, all production")
rdf = filt(rd)
print(f"  kept {len(rdf)} of {len(rd)} team-seasons with 25+ listed defenders in both seasons")

# honest: departures known before the season = drafted that spring, or a fourth season already played (any team)
drafted = {}
for f in sorted(glob.glob(os.path.join(ROOT, "history/cfb/draft/*.parquet"))):
    d = pd.read_parquet(f)
    for a, y in zip(d["athlete_id"].astype(str), d["year"]):
        drafted[a] = int(y)
seasons_by = DF[DF["prod"] > 0].groupby("athlete_id")["season"].apply(lambda s: sorted(set(s))).to_dict()
rows = []
for (s_, t_), v in DF[DF["prod"] > 0].groupby(["season", "team_id"]):
    if (s_, t_) not in good:
        continue
    gone = [(drafted.get(a) == s_ + 1) or (sum(1 for x in seasons_by[a] if x <= s_) >= 4) for a in v["athlete_id"]]
    rows.append({"season": s_ + 1, "team": t_, "ret": 1 - v["prod"][gone].sum() / v["prod"].sum(), "inc": 0.0})
rh = pd.DataFrame(rows)
j = rdf.merge(rh, on=["season", "team"], suffixes=("_h", "_k"))
print(f"  honest version: {len(rh)} team-seasons, mean {rh['ret'].mean():.2f} sd {rh['ret'].std():.2f}; "
      f"corr with the hindsight proxy {np.corrcoef(j['ret_h'], j['ret_k'])[0, 1]:.2f}", flush=True)

TT = attach(attach(T0, rdf, "d"), rh, "k")
run("returning D, coverage-filtered: x share back + direct", extra=ret_cols("d", "d", direct=True), T=TT)
run("returning D, coverage-filtered: + incoming transfers", extra=ret_cols("d", "d", direct=True, inc=True), T=TT)
run("returning D, known before the season (draft + 4th year): x share + direct", extra=ret_cols("k", "d", direct=True), T=TT)
# placebo: shuffle the hindsight share across teams within a season (should do nothing)
rng = np.random.default_rng(0)
rs = rdf.copy()
rs["ret"] = rs.groupby("season")["ret"].transform(lambda x: rng.permutation(x.to_numpy()))
TT2 = attach(T0, rs, "d")
run("placebo: shuffled returning share", extra=ret_cols("d", "d", direct=True), T=TT2)
