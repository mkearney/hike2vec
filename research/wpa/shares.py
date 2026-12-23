"""Does the quarterback get the right share of each kind of play? The tests behind his shares in research/wpa.md.

python research/wpa/shares.py

The first test is a change at quarterback: the same team, the same season, two quarterbacks. How much of a kind of play
is his shows up in how far the whole offense moves with what he did on those plays in every other season. The second
asks the same about handoffs: do they go better with a quarterback who runs? The third is ESPN's Total QBR, which splits
credit using film: with the right shares, quarterbacks who run a lot shouldn't come out lower here than there.

Needs the cached plays (scripts/s3_data.sh pull nfl). About a minute with four cores and OMP_NUM_THREADS=1."""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from hike2vec import epa, parse, qb, swings, wpa      # noqa: E402
from hike2vec.config import FIRST_SEASON, current_season      # noqa: E402

PARTS = list(wpa.QB_JOBS)
PRIOR = 300                    # average plays added to a quarterback's other seasons
OLD = {**wpa.SHARES, "scramble": 0.5, "qb_run": 0.5}      # before December 23, 2026
HILL = "2468609"               # Taysom Hill, a tight end and runner who also played quarterback
D = {}


def one(s: int) -> pd.DataFrame:
    """One season by quarterback and game: n (average plays, or snaps) and the offense's change on each kind of play and
    in all, against the opponent's usual, in points of win probability (unit "wpa") and in EPA (unit "epa")."""
    P = D["P"][D["P"]["season"] == s]
    Q = wpa.scrimmage(swings.grade(P, D["G"])[0], P, D["G"], D["qbs"])
    Q = Q[Q["unit"]].merge(P[["event_id", "i", "epa"]].assign(event_id=P["event_id"].astype(str)), on=["event_id", "i"])
    # the quarterback on the field: the last one to throw or run
    side = [Q["event_id"], Q["off"]]
    who = Q["qb_id"].where(Q["qb_id"].isin(D["qbs"]))
    Q["qb"] = who.groupby(side).ffill().groupby(side).bfill()
    out = []
    for unit, x, n in (("wpa", 100 * Q["d"], Q["n"]), ("epa", Q["epa"].fillna(0), pd.Series(1.0, Q.index))):
        q = Q[["event_id", "off", "def", "qb", "job"]].assign(x=x, n=n, snaps=1)
        _, de = wpa.strengths(q.groupby(["event_id", "off", "def"])[["x", "n"]].sum().reset_index())
        q["x"] -= q["def"].map(de) * q["n"]
        g = q.groupby(["qb", "event_id", "off"])
        t = g[["x", "n", "snaps"]].sum()
        for p in PARTS:
            t[p] = q["x"].where(q["job"] == p, 0.0).groupby([q["qb"], q["event_id"], q["off"]]).sum()
        t["runs"] = q["job"].isin(["scramble", "qb_run"]).groupby([q["qb"], q["event_id"], q["off"]]).sum()
        t["designed"] = (q["job"] == "qb_run").groupby([q["qb"], q["event_id"], q["off"]]).sum()
        h = q[(Q["kind"] == "rush") & Q["job"].isna() & ~Q["no_play"]].groupby(["qb", "event_id", "off"])["x"]
        t["handoffs"], t["handoff"] = h.size(), h.sum()
        out.append(t.fillna(0).reset_index().assign(season=s, unit=unit))
    return pd.concat(out)


def within(X: np.ndarray, y: np.ndarray, w: np.ndarray, team: pd.Series, who: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Weighted least squares inside each team-season: coefficients, and standard errors clustered by quarterback."""
    t = pd.factorize(team)[0]
    center = lambda v: v - (np.bincount(t, w * v) / np.bincount(t, w))[t]      # noqa: E731
    X, y = np.column_stack([center(v) for v in X.T]), center(y)
    A = np.linalg.inv(X.T @ (X * w[:, None]))
    b = A @ (X.T @ (w * y))
    k = pd.factorize(who)[0]
    S = np.zeros((k.max() + 1, len(b)))
    np.add.at(S, k, X * (w * (y - X @ b))[:, None])
    return b, np.sqrt(np.diag(A @ S.T @ S @ A))


def changes(T: pd.DataFrame) -> pd.DataFrame:
    """Coefficients (and standard errors, clustered by quarterback) of the whole offense's change per play on the
    quarterback's other seasons, within a team and season that used more than one."""
    c = ["x", *PARTS]
    T = T.assign(team=T["season"].astype(str) + "_" + T["off"])
    lg = T.groupby("season")[c].sum().div(T.groupby("season")["n"].sum(), axis=0)
    T[c] = T[c].to_numpy() - lg.reindex(T["season"]).to_numpy() * T[["n"]].to_numpy()
    here = T.groupby(["qb", "team"])[[*c, "n"]].sum()
    rest = here.groupby("qb").transform("sum") - here
    rate = rest[PARTS].div(rest["n"] + PRIOR, axis=0)
    X = pd.DataFrame({"pass": rate["pass"], "sack": rate["sack"], "his runs": rate["scramble"] + rate["qb_run"],
                      "flag": rate["qb_flag"], "played": (rest["n"] >= 200).astype(float)})
    T = T[(T["snaps"] >= 8)]
    T = T[T.groupby("team")["qb"].transform("nunique") > 1]
    Z = X.reindex(pd.MultiIndex.from_frame(T[["qb", "team"]])).to_numpy()
    b, se = within(Z, (T["x"] / T["n"]).to_numpy(), T["n"].to_numpy(), T["team"], T["qb"])
    print(f"  {len(T):,} games in {T['team'].nunique()} team-seasons with a change at quarterback")
    return pd.DataFrame({"share": b, "se": se}, X.columns).drop("played").round(2)


def handoffs(T: pd.DataFrame) -> str:
    """The change in a handoff's EPA for each extra designed run in 100 snaps the quarterback has in his other games,
    inside a team and season."""
    c = T.groupby("qb")[["designed", "snaps"]].transform("sum") - T[["designed", "snaps"]]
    lg = T["designed"].sum() / T["snaps"].sum()
    T = T.assign(rate=100 * (c["designed"] + 200 * lg) / (c["snaps"] + 200))[T["handoffs"] > 0]
    b, se = within(T[["rate"]].to_numpy(), (T["handoff"] / T["handoffs"]).to_numpy(), T["handoffs"].to_numpy(),
                   T["season"].astype(str) + T["off"], T["qb"])
    return f"{b[0]:+.4f} +/- {se[0]:.4f}"


def qbr(T: pd.DataFrame, box: pd.DataFrame, shares: dict) -> str:
    """How well a season's credit per play tracks Total QBR, and the QBR points left over per extra run in 100 snaps."""
    b = box[box["qbr"].notna()].fillna({"pass_att": 0, "rush_att": 0, "sacked": 0})
    b = b.assign(w=b["pass_att"] + b["rush_att"] + b["sacked"], qb=b["athlete_id"].astype(str))
    b = b[b["w"] > 0].assign(q=lambda d: d["qbr"] * d["w"]).groupby(["season", "qb"])[["q", "w"]].sum()
    t = T.groupby(["season", "qb"])[["n", "snaps", "runs", *PARTS]].sum()
    t["rate"] = sum(shares[p] * t[p] for p in PARTS) / t["n"]
    t = t.join(b[b["w"] >= 250], how="inner")
    X = np.c_[np.ones(len(t)), t["rate"], 100 * t["runs"] / t["snaps"]]
    y = (t["q"] / t["w"]).to_numpy()
    c = np.linalg.solve(X.T @ X, X.T @ y)
    e = y - X @ c
    se = np.sqrt(np.linalg.inv(X.T @ X)[2, 2] * (e @ e) / (len(t) - 3))
    return f"r {np.corrcoef(t['rate'], y)[0, 1]:.3f}, {c[2]:+.2f} +/- {se:.2f} QBR points per extra run ({len(t)} seasons)"


def main():
    seasons = range(FIRST_SEASON, current_season() + 1)
    G, box = parse.load("games", seasons), parse.load("players", range(wpa.FIRST_SEASON, current_season() + 1))
    P = epa.add_epa(epa.prepare(parse.load("plays", seasons), G), epa.load_model())
    D.update(P=P[P["season"] >= wpa.FIRST_SEASON], G=G, qbs=qb.quarterbacks(P[(P["kind"] == "pass") & P["passer_id"].notna()]))
    with ProcessPoolExecutor(4) as ex:
        T = pd.concat(ex.map(one, range(wpa.FIRST_SEASON, current_season() + 1)), ignore_index=True)
    for unit in ("wpa", "epa"):
        print(f"share of each kind of play that's his, in {unit}")
        print(changes(T[T["unit"] == unit]).to_string())
    E = T[T["unit"] == "epa"]
    print(f"EPA per handoff, for each extra designed run in 100 snaps: {handoffs(E)}, without Taysom Hill {handoffs(E[E['qb'] != HILL])}")
    for name, shares in (("half of his runs", OLD), ("three quarters", wpa.SHARES)):
        print(f"{name}: {qbr(T[T['unit'] == 'wpa'], box, shares)}")


if __name__ == "__main__":
    main()
