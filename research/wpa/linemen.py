"""Can linemen be told apart? The lineman tables in research/wpa.md, from build.py's files.

python research/wpa/build.py OUT site shared swapped
python research/wpa/linemen.py OUT

The first table compares ways to give linemen WPA. The second takes one clue at a time (his sacks, his penalties, runs
at his spot, and who made the tackle on them) and checks whether it says anything about a lineman next to his own
linemates. The runs need weekly depth charts, for who plays on which side, so that part covers 2013 through 2024."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from hike2vec import defenders, epa, parse, pipeline, qb, roster, wpa      # noqa: E402
from hike2vec.config import FIRST_SEASON, current_season      # noqa: E402
from report import load      # noqa: E402

LEAST = 300                     # average plays in a season
SPOTS = {"left end": ["LT"], "left tackle": ["LT"], "left guard": ["LG"], "up the middle": ["C"], "right guard": ["RG"],
         "right tackle": ["RT"], "right end": ["RT"]}


def espn_ids() -> pd.Series:
    p = pd.read_parquet(roster._file("players", "players.parquet", fresh=True), columns=["gsis_id", "espn_id"]).dropna()
    p = p.drop_duplicates("gsis_id").set_index("gsis_id")["espn_id"]
    return pd.to_numeric(p, errors="coerce").dropna().astype(int).astype(str)


def contracts() -> pd.DataFrame:
    """A veteran lineman's next deal: athlete_id, season (the one before he signed), and pay (log share of the cap)."""
    c = pd.read_parquet(roster._file("contracts", "historical_contracts.parquet", fresh=True))
    c["athlete_id"] = c["gsis_id"].map(espn_ids())
    c = c[c["position"].isin(["LT", "LG", "C", "RG", "RT"]) & c["athlete_id"].notna() & (c["year_signed"] > c["draft_year"].fillna(0))]
    c = c.sort_values("apy_cap_pct").drop_duplicates(["athlete_id", "year_signed"], keep="last")
    return c.assign(season=c["year_signed"] - 1, pay=np.log(c["apy_cap_pct"].clip(lower=.002)))[["athlete_id", "season", "pay"]]


def linemen(S: pd.DataFrame) -> pd.DataFrame:
    """One season's linemen with LEAST plays: team, spot, n, and their sacks and penalties each compared with the
    average at their spot."""
    d = S[(S["side"] == "off") & (S["grp"] == "OL")]
    g = d.groupby("athlete_id").agg(team=("team_id", lambda v: v.mode().iloc[0]), n=("n", "sum"), db=("db", "sum"), beat=("beat", "sum"),
                                    spot=("spot", lambda v: v.mode().iloc[0]))
    g = g[g["n"] >= LEAST]
    return g.assign(sacks=over(-g["beat"] / g["db"], g["spot"]))


def over(v, by):
    return v - v.groupby(by).transform("mean")


def judge(T: dict, cols: list, pay: pd.DataFrame, against=None) -> pd.DataFrame:
    """For each column, next to a lineman's own linemates: how it goes with ``against`` (itself by default) the next season,
    the same for linemen who changed teams, and how it goes with the next contract."""
    T = {s: t.assign(season=s, **{"in_" + c: over(t[c], t["team"]) for c in {*cols, *([against] if against else [])}}) for s, t in T.items()}
    J = pd.concat([T[s - 1].join(T[s], how="inner", rsuffix="_next") for s in T if s - 1 in T])
    A = pd.concat(T.values()).rename_axis("athlete_id").reset_index().merge(pay, on=["athlete_id", "season"])
    A["pay"] = over(A["pay"], A["spot"] == "T")
    moved, y = J[J["team"] != J["team_next"]], lambda c: f"in_{against or c}_next"      # noqa: E731
    out = pd.DataFrame({c: {"next season": J["in_" + c].corr(J[y(c)]), "changed teams": moved["in_" + c].corr(moved[y(c)]),
                            "next contract": A["in_" + c].corr(A["pay"]), "next contract, all": A[c].corr(A["pay"])} for c in cols}).T
    print(f"{len(J):,} pairs of seasons, {len(moved):,} with a new team, {len(A):,} contracts")
    return out.round(3)


def versions(out, pay):
    """Linemen's finished rates four ways, judged by next season's penalties and sacks at full price."""
    site, shared, swapped = (load(out, v) for v in ("site", "shared", "swapped"))
    old = dict(PAD={**wpa.PAD, "OL": 2500}, PULL={**wpa.PULL, "OL": 15000}, SACK=0.0)
    new = dict(PAD=wpa.PAD, PULL=wpa.PULL, SACK=wpa.SACK)
    R = {}
    for name, D, k in (("before", shared, old), ("penalties", site, {**new, "SACK": 0.0}), ("penalties and sacks", site, new),
                       ("sacks charged wrong", swapped, new)):
        for c, v in k.items():
            setattr(wpa, c, v)
        R[name] = {s: wpa.rates(S, U).loc["off", "r"] for s, (S, U, _) in D.items()}
    T = {}
    for s, (S, _, _) in site.items():
        t = linemen(S)
        gap = S[(S["side"] == "off")].groupby("athlete_id")["x"].sum() - shared[s][0][shared[s][0]["side"] == "off"].groupby("athlete_id")["x"].sum()
        # his penalties' part of his credit is what full price adds, over the part of the share that adds it
        own = gap.reindex(t.index) / (wpa.SHARES["ol_flag"] - wpa.SHARES["flag"]) / t["n"]
        t = t.assign(flags=over(own, t["spot"]), **{k: v[s].reindex(t.index) for k, v in R.items()})
        T[s] = t.assign(both=t["flags"] + wpa.SACK * t["sacks"] * t["db"] / t["n"])
    print(judge(T, list(R), pay, "both").to_string())
    b = pd.concat([t.assign(season=s) for s, t in T.items()])
    print("moved by", (b["penalties and sacks"] - b["before"]).mul(b["n"] / 100).abs().mean().round(3), "wins on average")
    return T


def runs(T: dict) -> dict:
    """Adds each starter's runs: ``at`` (how runs at his spot did next to the team's others) and ``matched`` (how rarely a
    run at his spot failed on a tackle by the kind of lineman he usually blocks)."""
    seasons = range(FIRST_SEASON, current_season() + 1)
    G, _ = pipeline.load_games(pipeline.refresh(seasons, offline=True), seasons)
    P = epa.add_epa(epa.prepare(parse.load("plays", seasons), G), epa.load_model())
    box = parse.load("players", seasons)
    P = P[P["season"].between(wpa.FIRST_SEASON, 2024)].assign(event_id=lambda d: d["event_id"].astype(str), off=lambda d: d["off"].astype(str))
    qbs = qb.quarterbacks(P[(P["kind"] == "pass") & P["passer_id"].notna()])
    ids, out = espn_ids(), {}
    sched = pd.read_csv(roster._file("schedules", "games.csv", fresh=True), usecols=["season", "week", "espn", "home_team", "away_team"]).dropna(subset=["espn"])
    sched["event_id"] = sched["espn"].astype("int64").astype(str)
    for s in sorted(P["season"].unique()):
        p = P[(P["season"] == s) & (P["kind"] == "rush") & P["run_dir"].isin(list(SPOTS)) & ~P["rusher_id"].isin(qbs) & ~P["no_play"].fillna(False).astype(bool)]
        p = p.assign(v=p["epa"].clip(-3, 3))
        d = pd.read_parquet(roster._file("depth_charts", f"depth_charts_{s}.parquet", fresh=False))
        d = d.assign(athlete_id=d["gsis_id"].map(ids), slot=d["depth_position"].str.strip(), team=d["club_code"])
        d = d[d["slot"].isin(["LT", "LG", "C", "RG", "RT"]) & (d["depth_team"].astype(str) == "1")][["week", "team", "athlete_id", "slot"]].dropna()
        g = sched[sched["season"] == s]
        g = pd.concat([g[["event_id", "week", f"{h}_team"]].set_axis(["event_id", "week", "team"], axis=1) for h in ("home", "away")])
        d = d.merge(g, on=["week", "team"])
        snaps = wpa.snap_counts(int(s), G)
        d = d.merge(snaps[(snaps["grp"] == "OL") & (snaps["off"] > 0.5)][["event_id", "team_id", "athlete_id"]], on=["event_id", "athlete_id"])
        C = defenders.credits(P[P["season"] == s], box[box["season"] == s])
        C = C[C["role"] == "tkl"].assign(event_id=lambda c: c["event_id"].astype(str))
        C = C.merge(snaps[["event_id", "athlete_id", "spot"]], on=["event_id", "athlete_id"])
        C = C.groupby(["event_id", "i", "spot"])["share"].sum().unstack(fill_value=0)[list(wpa.BEATEN)].reset_index()
        p = p[["event_id", "i", "off", "run_dir", "v", "success"]].merge(C, on=["event_id", "i"], how="left").fillna({"edge": 0, "inside": 0})
        p["slot"] = p["run_dir"].map(lambda r: SPOTS[r][0])
        p["lost"] = np.where(p["slot"].isin(["LT", "RT"]), p["edge"], p["inside"]) * (p["success"].astype(float) < 0.5)
        a = p.groupby(["event_id", "off", "slot"]).agg(v=("v", "sum"), k=("v", "size"), lost=("lost", "sum")).reset_index()
        tm = p.groupby("off")["v"].agg(["sum", "size"])
        m = d.merge(a, left_on=["event_id", "team_id", "slot"], right_on=["event_id", "off", "slot"])
        m = m.groupby("athlete_id").agg(v=("v", "sum"), k=("k", "sum"), lost=("lost", "sum"), off=("off", "last"))
        m = m[m["k"] >= 30]
        rest = (m["off"].map(tm["sum"]) - m["v"]) / (m["off"].map(tm["size"]) - m["k"])
        t = T[s].join(pd.DataFrame({"at": m["v"] / m["k"] - rest, "matched": -m["lost"] / m["k"]}))
        out[int(s)] = t.assign(at=over(t["at"], t["spot"]), matched=over(t["matched"], t["spot"]))
    return out


def main(out):
    pay = contracts()
    T = versions(out, pay)
    print(judge(T, ["sacks", "flags"], pay).to_string())
    print(judge({s: t.dropna(subset=["at", "matched"]) for s, t in runs(T).items()}, ["at", "matched"], pay).to_string())


if __name__ == "__main__":
    main(sys.argv[1])
