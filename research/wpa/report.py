"""Does WPA carry over? The tables in research/wpa.md, from build.py's files. Also writes the numbers on WPA's model
card (artifacts/nfl/wpa_backtest.json).

python research/wpa/report.py OUT"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from hike2vec import model_cards, wpa      # noqa: E402
from hike2vec.config import ARTIFACTS      # noqa: E402

GROUPS = {"QB": ("off", ["QB"]), "RB, WR, TE": ("off", ["RB", "WR", "TE"]), "OL": ("off", ["OL"]),
          "DL, LB": ("def", ["DL", "LB"]), "DB": ("def", ["DB"])}


def load(out, version):
    return {int(f.stem.split("_")[1]): pickle.load(open(f, "rb")) for f in sorted(Path(out).glob(f"{version}_*.pkl"))}


def next_season(D, R, col="r"):
    """Every unit's games, with the sum of its players' rates from the season before, weighted by snaps, by group."""
    rows = []
    for s in sorted(D)[1:]:
        S, U, _ = D[s]
        M = U.assign(season=s)
        at = pd.MultiIndex.from_frame(S[["side", "athlete_id"]])
        v = S["sn"] * R[s - 1][col].reindex(at).fillna(0).to_numpy()
        for g, (side, pos) in GROUPS.items():
            m = (S["side"] == side) & S["grp"].isin(pos)
            t = v[m].groupby([S.loc[m, "event_id"], S.loc[m, "team_id"]]).sum()
            M[g] = t.reindex(pd.MultiIndex.from_frame(M[["event_id", side]])).fillna(0).to_numpy()
        rows.append(M)
    M = pd.concat(rows)
    M["off_sum"], M["def_sum"] = M[["QB", "RB, WR, TE", "OL"]].sum(axis=1), M[["DL, LB", "DB"]].sum(axis=1)
    return M


def fit(M, cols):
    """Weighted least squares of a unit's change per play on ``cols``: R2 in percent, and each coefficient with a
    standard error clustered by team-season on both sides."""
    y, w = (M["x"] / M["n"]).to_numpy(), M["n"].to_numpy()
    X = np.c_[np.ones(len(M)), M[cols]]
    A = np.linalg.inv(X.T @ (X * w[:, None]))
    b = A @ (X.T @ (w * y))
    e = y - X @ b
    V = 0
    for side in ("off", "def"):
        c = pd.factorize(M["season"].astype(str) + M[side])[0]
        Z = np.zeros((c.max() + 1, X.shape[1]))
        np.add.at(Z, c, X * (e * w)[:, None])
        V = V + Z.T @ Z
    se = np.sqrt(np.diag(A @ V @ A))
    r2 = 100 * (1 - np.sum(w * e ** 2) / np.sum(w * (y - np.average(y, weights=w)) ** 2))
    return r2, dict(zip(cols, zip(b[1:], se[1:])))


def repeat(D, R, col, least=300):
    """Correlation of a player's rate this season with his raw rate the next, for everyone and for team changers."""
    rows = []
    for s in sorted(D)[1:]:
        t0, t1 = (D[k][0].groupby(["side", "athlete_id"])["team_id"].agg(lambda v: v.mode().iloc[0]) for k in (s - 1, s))
        a, b = R[s - 1], R[s]
        j = a[a["n"] >= least].join(b[b["n"] >= least], how="inner", lsuffix="0", rsuffix="1")
        rows.append(j.assign(moved=t0.reindex(j.index) != t1.reindex(j.index)).reset_index())
    J = pd.concat(rows)
    c = lambda d: f"{d[col + '0'].corr(d['raw1']):.2f} ({len(d):,})"      # noqa: E731
    pos = {"QB": ["QB"], "RB": ["RB"], "WR": ["WR"], "TE": ["TE"], "OL": ["OL"], "DL": ["DL"], "LB": ["LB"], "DB": ["DB"]}
    out = {g: (c(J[J["grp0"].isin(p)]), c(J[J["grp0"].isin(p) & J["moved"]])) for g, p in pos.items()}
    for side in ("off", "def"):
        out[side] = c(J[J["side"] == side]), c(J[(J["side"] == side) & J["moved"]])
    return out


def main(out):
    keep = dict(PAD=wpa.PAD, PULL=wpa.PULL)
    hard = {k: 1e12 for k in wpa.PULL}
    versions = [("forecast", "forecast", keep), ("schedule", "schedule", keep),
                ("raw", "site", dict(PAD={k: 1e-6 for k in wpa.PAD}, PULL=hard)),
                ("no_ridge", "site", dict(PAD=wpa.PAD, PULL=hard)), ("site", "site", keep)]
    res = {}
    judge = load(out, "site")                 # every version predicts the same thing: even-start changes
    for name, v, k in versions:
        D = load(out, v)
        wpa.PAD, wpa.PULL = k["PAD"], k["PULL"]
        R = {s: wpa.rates(S, U, line=line) for s, (S, U, line) in D.items()}
        M = next_season(judge, R)
        r2, b = fit(M, ["off_sum", "def_sum"])
        late, _ = fit(M[M["season"] >= 2021], ["off_sum", "def_sum"])
        res[name] = round(r2, 2)
        print(f"{name:10s} R2 {r2:.2f} (2021 on {late:.2f}), slopes " + ", ".join(f"{x:.2f} +/- {se:.2f}" for x, se in b.values()))
    print("unit games", len(M), "by group:", {g: f"{x:.2f} +/- {se:.2f}" for g, (x, se) in fit(M, list(GROUPS))[1].items()})
    rep = repeat(D, R, "r")
    print("next season's rate (all, changed teams):", rep)
    num = lambda k, j: float(rep[k][j].split()[0])      # noqa: E731
    card = {"r2": res, "off": num("off", 0), "def": num("def", 0), "off_moved": num("off", 1), "def_moved": num("def", 1),
            "games": len(M) // 2, "seasons": [int(M["season"].min()), int(M["season"].max())]}
    (ARTIFACTS / "wpa_backtest.json").write_text(json.dumps(card, indent=1) + "\n")
    model_cards.stamp("wpa_backtest")


if __name__ == "__main__":
    main(sys.argv[1])
