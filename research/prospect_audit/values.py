"""The checks on the player values: who gets named, whether the opponent matters, how far to shrink a small sample, what a
backup is worth, and whether single big plays need a cap. For the NFL, also the tackle weight and the return odds.

usage: HIKE2VEC_LEAGUE=nfl python research/prospect_audit/values.py STATE.pkl      (build.py makes the file; one to three minutes)"""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from hike2vec import defenders, epa, parse, players, qb      # noqa: E402
from hike2vec.config import COLLEGE, FIRST_SEASON      # noqa: E402

st = pickle.loads(Path(sys.argv[1]).read_bytes())
o = epa.offense_plays(st["P"])
NOW = st["S_now"]
WHO = {"db": ("passer_id", o["kind"] == "pass", "pass_d", 200, 1), "rush": ("rusher_id", o["kind"] == "rush", "rush_d", 80, 2),
       "tgt": ("target_id", (o["kind"] == "pass") & ~o["sack"].astype(bool), "pass_d", 50, 4)}      # id, plays, defense, a regular's plays, a team's regulars
OLD = {"db": (250.0, -0.08), "rush": (120.0, -0.04), "tgt": (80.0, -0.06)}                            # shrinkage before the audit
LEVEL = {(s, str(t)): v["level"] for s, m in (st["members"] or {}).items() for t, v in m.items()}


def named():
    inc = o[WHO["tgt"][1] & ~o["complete"].astype(bool) & ~o["interception"].astype(bool)]
    print("incompletions that name the receiver:", inc.groupby("season")["target_id"].apply(lambda x: x.notna().mean()).round(2).to_dict())
    for role, (c, m, *_) in WHO.items():
        x = o[m].groupby("season")[c].apply(lambda x: x.notna().mean())
        print(f"{role}: plays that name the player, {FIRST_SEASON} {x.iloc[0]:.1%}, lowest since {x.iloc[1:].min():.1%}")


def by_game(role, cap=None):
    """Each player-game's plays, with EPA against the season's average, raw (x0) and with the defense taken out (x)."""
    c, m, rating, *_ = WHO[role]
    d = o.loc[m & o[c].notna(), ["season", "event_id", c, "off", "def", "epa"]].rename(columns={c: "pid"})
    if cap:
        d["epa"] = d["epa"].clip(-cap, cap)
    r = st["finals"].assign(team=lambda f: f["team"].astype(str)).set_index(["season", "team"])[rating]
    d["level"] = [LEVEL.get(k, "") for k in zip(d["season"], d["off"].astype(str))]
    d["x0"] = d["epa"] - d.groupby("season")["epa"].transform("mean")
    d["x"] = d["epa"] - np.nan_to_num(r.reindex(pd.MultiIndex.from_arrays([d["season"], d["def"].astype(str)])).to_numpy())
    d["x"] -= d.groupby(["season", "level"])["x"].transform("mean")
    return d.groupby(["season", "pid", "event_id"]).agg(n=("x", "size"), x=("x", "sum"), x0=("x0", "sum"), off=("off", "last"), level=("level", "last")).reset_index()


def halves(g):
    """Every player-season twice: its odd games with its even games to predict, and the other way around."""
    odd = g.sort_values(["season", "pid", "event_id"]).groupby(["season", "pid"]).cumcount().reindex(g.index) % 2
    A, B = (g[odd == k].groupby(["season", "pid"])[["n", "x", "x0"]].sum() for k in (0, 1))
    return pd.concat([A.join(B, rsuffix="2", how="inner"), B.join(A, rsuffix="2", how="inner")])


def miss(h, k, p, e="x"):
    return float((h["n2"] * (h[e + "2"] / h["n2"] - (h[e] + k * p) / (h["n"] + k)) ** 2).sum() / h["n2"].sum())


def constants():
    K, S = (40, 60, 80, 100, 120, 140, 160, 200, 250, 300), np.arange(-0.16, 0.05, 0.02)
    for role, (*_, top) in WHO.items():
        g = by_game(role)
        g = g[g["season"] >= 2009]
        h = halves(g)
        season, now, old = h.index.get_level_values("season"), players.ROLE[role], OLD[role]
        best = min((miss(h, k, p), k, round(float(p), 2)) for k in K for p in S)
        got = {"picked": 0.0, "old": 0.0}
        for Y in range(2014, NOW + 1):                                  # picked on the seasons before each one
            _, k, p = min((miss(h[season < Y], k, p), k, p) for k in K for p in S)
            t = h[season == Y]
            got = {"picked": got["picked"] + t["n2"].sum() * miss(t, k, p), "old": got["old"] + t["n2"].sum() * miss(t, *old)}
        t = g.groupby(["season", "off", "pid"])[["n", "x"]].sum().reset_index()
        back = t[(t.groupby(["season", "off"])["n"].rank(ascending=False, method="first") > top) & (t["n"] >= 10)]
        print(f"{role}: the best shrinkage is {best[1]} plays toward {best[2]:+.2f}. Miss against the old constants: ours {miss(h, *now) / miss(h, *old) - 1:+.2%}, "
              f"picked on earlier seasons only {got['picked'] / got['old'] - 1:+.2%}. Backups average {back['x'].sum() / back['n'].sum():+.3f}")
        raw = min(miss(h, k, p, "x0") for k in K for p in S)
        base = lambda e: float((h["n2"] * (h[e + "2"] / h["n2"]) ** 2).sum() / h["n2"].sum())      # noqa: E731  (calling everyone average)
        print(f"  taking the defense out cuts the miss by {1 - best[0] / raw:.1%}. Share of the other half's spread explained: {1 - raw / base('x0'):.1%} before, {1 - best[0] / base('x'):.1%} after")


def carry():
    """The published values, before and after: how well a season's Value tracks the next one's, among regulars."""
    new = players.role_epa(st["P"], defense=st["finals"], members=st["members"])
    for role, (*_, reg, _) in WHO.items():
        g = by_game(role)
        a = g.groupby(["season", "pid"]).agg(n=("n", "sum"), x0=("x0", "sum"), level=("level", "last")).reset_index()
        b = new[new["role"] == role].groupby(["season", "athlete_id"])[["n", "epa_rel"]].sum().rename_axis(["season", "pid"]).reset_index()
        a["v"] = players.shrunk(a["n"], a["x0"], role, OLD[role][1]) if OLD[role][0] == players.ROLE[role][0] else (a["x0"] + OLD[role][0] * OLD[role][1]) / (a["n"] + OLD[role][0])
        b["v"] = players.shrunk(b["n"], b["epa_rel"], role)
        out = {}
        for name, t in (("before", a), ("after", b)):
            t = t[t["n"] >= reg]
            z = t.merge(t.assign(season=t["season"] - 1), on=["season", "pid"], suffixes=("", "2"))
            out[name] = np.corrcoef(z["v"], z["v2"])[0, 1]
        print(f"{role}: a season's Value against the next one's, before {out['before']:.3f}, after {out['after']:.3f}")
        if COLLEGE:
            lv = a.set_index(["season", "pid"])["level"]
            top = lambda t: [t[(t["season"] == s) & (t["n"] >= reg)].nlargest(25, "v").set_index(["season", "pid"]).index.map(lv).tolist().count("FCS") for s in range(NOW - 4, NOW + 1)]      # noqa: E731
            print(f"  FCS players in the top 25, last five seasons, before: {top(a)}")


def capped():
    for role, (*_, reg, _) in WHO.items():
        out, full = [], by_game(role).groupby(["season", "pid"])[["n", "x"]].sum()
        for cap in (None, 4, 3, 2):
            a = by_game(role, cap).groupby(["season", "pid"])[["n", "x"]].sum()
            a, nxt = a[a["n"] >= reg], full[full["n"] >= reg].rename(index=lambda s: s - 1, level="season")
            z = a.join(nxt, rsuffix="2", how="inner")
            out.append(f"{cap or 'none'} {np.corrcoef(z['x'] / z['n'], z['x2'] / z['n2'])[0, 1]:.3f}")
        print(f"{role}: capping each play's EPA, and how well a season then tracks the next: {', '.join(out)}")


def tackles():
    """The share of a failed play's value a tackler gets, picked on the seasons before each one: whose sums of last season's
    values track this season's team defense best."""
    D, W = defenders, (0, 0.1, 0.25, 0.5, 0.75, 1.0)
    p = o[o["season"] >= D.FIRST_SEASON]
    key = pd.Series(list(zip(p["event_id"].astype(str), p["i"])), index=p.index)
    for role, c, noun in (("sack", "sack", "sacks"), ("int", "interception", "interceptions")):
        who = st["credits"][st["credits"]["role"] == role]
        x = key[p[c].astype(bool)].isin(set(zip(who["event_id"].astype(str), who["i"]))).groupby(p["season"]).mean()
        print(f"{noun} that name a defender: {x.min():.0%} to {x.max():.0%} a season")
    reg = set(st["G"].loc[st["G"]["stype"] == 2, "event_id"].astype(str))
    pv = D.play_values(st["credits"][st["credits"]["event_id"].astype(str).isin(reg)])
    box = parse.load("players", range(D.FIRST_SEASON, NOW + 1)).astype({"athlete_id": str, "team_id": str, "event_id": str})
    b = box[box["event_id"].isin(reg) & box["cats"].fillna("").str.contains("defensive|interceptions")]
    g = b.groupby(["season", "athlete_id", "event_id"])["pd"].sum().reset_index()
    ix = pd.MultiIndex.from_frame(g[["athlete_id", "event_id"]])
    pts = lambda m: pv[m].assign(event_id=pv.loc[m, "event_id"].astype(str)).groupby(["athlete_id", "event_id"])["pts"].sum().reindex(ix).fillna(0).to_numpy()      # noqa: E731
    g["other"], g["tkl"] = pts(pv["role"] != "tkl") + g["pd"].fillna(0) * g["season"].map(st["pd_value"]), pts(pv["role"] == "tkl") / D.TACKLE
    used = b.groupby(["season", "team_id", "athlete_id"])["event_id"].nunique().rename("g").reset_index()
    allowed = st["finals"].assign(team_id=lambda f: f["team"].astype(str)).set_index(["season", "team_id"])["epa_d"]

    def track(w):
        s = g.assign(p=g["other"] + w * g["tkl"]).groupby(["season", "athlete_id"])["p"].agg(["size", "sum"])
        low = (s["sum"] / s["size"])[s["size"] >= 8].quantile(0.25)
        v = ((s["sum"] + D.PRIOR_G * low) / (s["size"] + D.PRIOR_G)).rename("v").rename(index=lambda x: x + 1, level="season").reset_index()
        t = used.merge(v, on=["season", "athlete_id"], how="left").fillna({"v": low})
        t = t.assign(s=t["g"] * t["v"]).groupby(["season", "team_id"])["s"].sum().to_frame().join(allowed).dropna()
        return (t - t.groupby("season").transform("mean"))[lambda x: x.index.get_level_values("season") > D.FIRST_SEASON]
    T = {w: track(w) for w in W}
    r = lambda t: -np.corrcoef(t["s"], t["epa_d"])[0, 1]      # noqa: E731
    print("tackle weight, and how well last season's values track this season's team defense:", {w: round(float(r(t)), 3) for w, t in T.items()})
    print("  picked on earlier seasons only:", {Y: max(W, key=lambda w: r(T[w][T[w].index.get_level_values("season") < Y])) for Y in range(D.FIRST_SEASON + 6, NOW + 1)})


def returns():
    """Each season's absences forecast from the ones before it: how likely an injured starter was to be back by week k."""
    qg = qb.qb_games(st["P"], st["G"], parse.load("players", range(FIRST_SEASON, NOW + 1)))
    ab = qb.absences(qb.pregame(qg, st["G"], qb.draft_priors())[0], st["G"])
    rows = []
    for Y in range(2013, NOW + 1):
        c = qb.return_curve(ab[ab["season"] < Y])
        for r in ab[(ab["season"] == Y) & (ab["qb_val"] > qb.RETURN_MIN_VAL)].itertuples():
            for k in range(1, 9):
                if not r.back and r.weeks < k:                          # the season ended first, so nobody knows
                    break
                rows.append((k, c[k], float(r.back and r.weeks <= k)))
    R = pd.DataFrame(rows, columns=["week", "said", "back"])
    print("back within k weeks, forecast and real:", ", ".join(f"{k}: {x['said'].mean():.2f}/{x['back'].mean():.2f}" for k, x in R.groupby("week")))
    print(f"  Brier score {((R['said'] - R['back']) ** 2).mean():.3f}, against {((R['back'].mean() - R['back']) ** 2).mean():.3f} for one number every week")


if __name__ == "__main__":
    named()
    constants()
    carry()
    capped()
    if not COLLEGE:
        tackles()
        returns()
