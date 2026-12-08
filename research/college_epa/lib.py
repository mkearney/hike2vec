# Research script. Inputs are the parquet files build_plays.py (college) and nfl_build.py (NFL) write to /tmp/bud.
import numpy as np, pandas as pd, scipy.sparse as sp

def garbage(p):
    """CFBD garbage time: pre-play margin > 38 in Q2, > 28 in Q3, > 22 in Q4."""
    ev = p["event_id"]
    hs = p.groupby(ev)["hs_c"].shift().fillna(0); as_ = p.groupby(ev)["as_c"].shift().fillna(0)
    m = (hs - as_).abs()
    q = p["q"].fillna(1)
    return ((q == 2) & (m > 38)) | ((q == 3) & (m > 28)) | ((q == 4) & (m > 22))

def play_ridge(o, games, alpha=175.0, col="epa"):
    """Bud Davis style: per play, epa ~ off[team] + def[opp] + hfa (+1 home offense, -1 away, 0 neutral), ridge alpha
    on everything but the intercept (sklearn Ridge penalizes hfa too; we follow that)."""
    o = o[o[col].notna()]
    gi = games.set_index("event_id")
    neutral = o["event_id"].map(gi["neutral"]).fillna(False).astype(bool).to_numpy()
    home = o["off"].to_numpy() == o["event_id"].map(gi["home_id"]).to_numpy()
    defn = np.where(home, o["event_id"].map(gi["away_id"]), o["event_id"].map(gi["home_id"]))
    teams = sorted(set(o["off"]) | set(defn))
    idx = {t: i for i, t in enumerate(teams)}
    T, n = len(teams), len(o)
    r = np.arange(n)
    hfa = np.where(neutral, 0.0, np.where(home, 1.0, -1.0))
    X = sp.csr_matrix((np.r_[np.ones(n), np.ones(n), hfa],
                       (np.r_[r, r, r], np.r_[o["off"].map(idx).to_numpy(), T + pd.Series(defn).map(idx).to_numpy(), np.full(n, 2 * T)])),
                      shape=(n, 2 * T + 1))
    y = o[col].to_numpy(float)
    Xc = X.toarray() if False else X
    # centre (intercept unpenalized), then solve normal equations
    xm = np.asarray(X.mean(0)).ravel(); ym = y.mean()
    A = (X.T @ X).toarray() - n * np.outer(xm, xm)
    A[np.diag_indices_from(A)] += alpha
    b = X.T @ y - n * xm * ym
    beta = np.linalg.solve(A, b)
    mu = ym - xm @ beta
    out = pd.DataFrame({"team": teams, "epa_o": mu + beta[:T], "epa_d": mu + beta[T:2 * T]})
    out.attrs["hfa"] = beta[2 * T]
    return out
