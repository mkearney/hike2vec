"""Can linemen be told apart? The lineman tables in research/wpa.md.

python research/wpa/linemen.py

The main test is next season, inside one team. When a team's lineup changes from play to play or game to game, with the
same quarterback in the same season, do the plays go better with the linemen we rated higher the season before? A good
team can't fake that. The other two tests are outside opinions: a lineman's next contract and his Pro Bowls, next to the
linemates he played with."""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from hike2vec import blocking, roster, wpa      # noqa: E402

LEAST = 300                     # snaps in a season
CAREER = 2500                   # snaps, for Pro Bowls
R, B = pd.read_parquet(blocking.LINEUPS), pd.read_parquet(blocking.PRESSURES)
SEASONS = range(2014, int(R["season"].max()) + 1)
SETTINGS = {"Lineups and pressures (on the site)": {}, "Lineups only": {"PRESSURE": 0.0}, "Pulled in a third as much": {"RIDGE": {"pass": 870.0, "run": 470.0}},
            "Pulled in three times as much": {"RIDGE": {"pass": 7800.0, "run": 4200.0}}, "Every season counts the same": {"DECAY": 1.0}}


def rate(settings: dict) -> dict:
    before = {k: getattr(blocking, k) for k in settings}
    for k, v in settings.items():
        setattr(blocking, k, v)
    out = {s: blocking.ratings(R, B, s) for s in SEASONS}
    for k, v in before.items():             # a worker can run more than one
        setattr(blocking, k, v)
    return out


def next_season(T: dict, kind: str) -> tuple[float, float]:
    """The slope of a group of plays' EPA on its linemen's summed ratings from the season before, inside a team's season
    with one quarterback and against the same defenses, and its standard error. 1 means the ratings are the right size."""
    a = b = v = 0.0
    for s in SEASONS:
        if s - 1 not in T:
            continue
        d = R[(R["season"] == s) & (R["kind"] == kind)].reset_index(drop=True)
        w = d[["line", "share"]].apply(lambda c: c.str.split(";")).explode(["line", "share"])
        z = (T[s - 1][kind].reindex(w["line"]).fillna(0).to_numpy() * pd.to_numeric(w["share"]).fillna(0)).groupby(level=0).sum().to_numpy()
        w = np.sqrt(d["n"].to_numpy(float))
        X = np.c_[pd.get_dummies(d["off"] + d["qb"]).to_numpy(float), pd.get_dummies(d["def"]).to_numpy(float)[:, 1:]] * w[:, None]
        q, _ = np.linalg.qr(X)
        z, y = (c - q @ (q.T @ c) for c in (z * w, (d["e"] / d["n"]).to_numpy(float) * w))
        a, b, v = a + z @ y, b + z @ z, v + ((z * y) ** 2).sum()
    return a / b, np.sqrt(v) / b


def espn_ids(column: str) -> dict:
    p = pd.read_parquet(roster._file("players", "players.parquet", fresh=True), columns=[column, "espn_id"]).dropna().drop_duplicates(column)
    return dict(zip(p[column], pd.to_numeric(p["espn_id"]).astype("int64").astype(str)))


def contracts() -> pd.DataFrame:
    """A veteran lineman's next deal: athlete_id, season (the one before he signed), and pay (log share of the cap)."""
    c = pd.read_parquet(roster._file("contracts", "historical_contracts.parquet", fresh=True))
    c["athlete_id"] = c["gsis_id"].map(espn_ids("gsis_id"))
    c = c[c["position"].isin(["LT", "LG", "C", "RG", "RT"]) & c["athlete_id"].notna() & (c["year_signed"] > c["draft_year"].fillna(0))]
    c = c.sort_values("apy_cap_pct").drop_duplicates(["athlete_id", "year_signed"], keep="last")
    c = c.assign(season=c["year_signed"] - 1, pay=np.log(c["apy_cap_pct"].clip(lower=.002)))
    tackle = c["position"].isin(["LT", "RT"])
    return c.assign(pay=c["pay"] - c["pay"].groupby(tackle).transform("mean"))[["athlete_id", "season", "pay"]]


def pro_bowls() -> pd.Series:
    d = pd.read_parquet(roster._file("draft_picks", "draft_picks.parquet", fresh=False), columns=["pfr_player_id", "probowls"])
    return d.assign(a=d["pfr_player_id"].map(espn_ids("pfr_id"))).dropna(subset=["a"]).set_index("a")["probowls"].fillna(0)


def judge(S: pd.DataFrame, col: str, pay: pd.DataFrame, bowls: pd.Series) -> dict:
    """``S``: linemen's seasons, with athlete_id, season, team_id, snaps, and the rate in ``col``."""
    S = S[S["snaps"] >= LEAST]
    S = S.assign(near=S[col] - S.groupby(["season", "team_id"])[col].transform("mean"))
    X = S.merge(pay, on=["athlete_id", "season"])
    g = S.groupby("athlete_id").agg(n=("snaps", "sum"), near=("near", "mean"))
    g = g[g["n"] >= CAREER].join(bowls, how="inner")
    return {"next contract": X["near"].corr(X["pay"]), "Pro Bowls": g["near"].corr(g["probowls"]), "team's share": 1 - S["near"].var() / S[col].var(),
            "contracts": len(X), "careers": len(g)}


def main():
    with ProcessPoolExecutor(4) as ex:
        T = dict(zip(SETTINGS, ex.map(rate, SETTINGS.values())))
    W = pd.read_parquet(wpa.HIST_FILE)
    W = W[(W["grp"] == "OL") & (W["season"] >= SEASONS[0])]
    pay, bowls = contracts(), pro_bowls()
    out = {}
    for name, t in T.items():
        r = pd.concat([x.assign(season=s) for s, x in t.items()]).rename_axis("athlete_id").reset_index()
        S = W.merge(r, on=["athlete_id", "season"], how="left").fillna({"pass": 0.0, "run": 0.0})
        row = {k: "{:.2f} ({:.2f})".format(*next_season(t, k)) for k in ("pass", "run")}
        out[name] = {**row, **judge(S.assign(r=0.6 * S["pass"] + 0.4 * S["run"]), "r", pay, bowls)}
    print(pd.DataFrame(out).T.to_string(float_format="{:.3f}".format))
    print("WPA per snap:", judge(W.assign(r=W["wpa"] / W["snaps"]), "r", pay, bowls))


if __name__ == "__main__":
    main()
