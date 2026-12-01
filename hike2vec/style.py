"""Team identities: how a team plays, separate from how well.

Each team-season gets a dozen tendencies per side of the ball from the play-by-play (how often it throws when the
game situation doesn't force it, how deep, how fast, from the shotgun, on fourth down...). Rates are shrunk toward
the league average by how many plays they rest on, and stated relative to that season's league, so a 2010 offense
and a 2026 offense are compared with their own peers. A factor analysis (varimax) of every team-season since 2009
gives three named dimensions per side, and k-means on those gives five archetypes per side. The names are written
by hand from the loadings and centroids (artifacts/<league>/style/style_names.json).

College play text doesn't say shotgun or no huddle, how deep a pass went, where a run went, or whether a dropback
became a scramble, so college styles use the tendencies that are left plus third-down conversion rate.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .config import ARTIFACTS, COLLEGE

STYLE_DIR = ARTIFACTS / "style"
STYLE_DIR.mkdir(parents=True, exist_ok=True)

OFF = {
    "proe": "Pass rate over expected (neutral situations)",
    "deep": "Share of throws that go deep (15+ air yards)",
    "shotgun": "Snaps from shotgun",
    "no_huddle": "Snaps with no huddle",
    "pace": "Plays per minute in neutral situations (faster = higher)",
    "outside": "Runs to the edge (end or tackle) rather than inside",
    "scramble": "Scrambles per dropback",
    "sack": "Sacks per dropback",
    "go4": "Goes for it on 4th and short",
    "explosive": "Plays of 20+ yards",
    "pass_sr": "Pass success rate",
    "rush_sr": "Run success rate",
}
DEF = {
    "opp_proe": "Opponents' pass rate over expected",
    "opp_deep": "Share of opponents' throws that go deep",
    "sack": "Sacks per opponent dropback",
    "hits": "QB hits per opponent dropback",
    "takeaway": "Takeaways per play",
    "explosive": "Plays of 20+ yards allowed",
    "pass_sr": "Opponents' pass success rate",
    "rush_sr": "Opponents' run success rate",
    "opp_scramble": "Opponents' scrambles per dropback",
    "opp_outside": "Opponents' runs to the edge",
}
if COLLEGE:
    OFF = {k: OFF[k] for k in ("proe", "pace", "sack", "go4", "explosive", "pass_sr", "rush_sr")}
    OFF["third"] = "Third-down conversion rate"
    DEF = {k: DEF[k] for k in ("opp_proe", "sack", "takeaway", "explosive", "pass_sr", "rush_sr")}
    DEF["third"] = "Opponents' third-down conversion rate"
BLOCKS = {"offense": OFF, "defense": DEF}
N_FACT, N_ARCH = 3, 5
SHRINK = 150.0   # plays of prior weight toward the league rate


def _neutral(p: pd.DataFrame) -> pd.Series:
    diff = (p["hs_c"] - p["as_c"]).where(p["is_home"] == 1, p["as_c"] - p["hs_c"])
    return p["down"].between(1, 3) & diff.abs().le(10) & p["q"].le(3) & p["kind"].isin(["pass", "rush"])


def expected_pass(p: pd.DataFrame) -> np.ndarray:
    """P(pass) from down, distance, field position, time, score and season: a logistic regression per season."""
    from sklearn.linear_model import LogisticRegression
    out = np.full(len(p), np.nan)
    diff = (p["hs_c"] - p["as_c"]).where(p["is_home"] == 1, p["as_c"] - p["hs_c"]).clip(-21, 21)
    X = np.column_stack([p["down"] == 1, p["down"] == 2, p["down"] == 3, np.log1p(p["togo"].clip(1, 30)),
                         p["yl100"] / 100, p["hsec"] / 1800, diff / 14, (p["hsec"] < 120)]).astype(float)
    y = (p["kind"] == "pass").to_numpy(float)
    for s in p["season"].unique():
        m = (p["season"] == s).to_numpy()
        out[m] = LogisticRegression(max_iter=500).fit(X[m], y[m]).predict_proba(X[m])[:, 1]
    return out


def team_season(p: pd.DataFrame) -> pd.DataFrame:
    """Raw tendencies for every team-season, offense (o_*) and defense (d_*), with play counts."""
    s = p[p["kind"].isin(["pass", "rush"]) & p["down"].between(1, 4) & ~p["no_play"] & ~p["kneel"] & ~p["spike"]].copy()
    s["xpass"] = expected_pass(s)
    s["neutral"] = _neutral(s)
    s["is_pass"] = (s["kind"] == "pass").astype(float)
    s["db"] = s["is_pass"]
    s["outside_run"] = s["run_dir"].str.contains("end|tackle", na=False).astype(float).where(s["run_dir"].notna())
    s["deep_f"] = s["deep"].astype("float").where(s["deep"].notna())
    s["expl"] = (s["yds"].fillna(0) >= 20).astype(float)
    s["take"] = (s["interception"] | s["fumble_lost"]).astype(float)
    s["conv"] = ((s["yds"].fillna(0) >= s["togo"]) | s["td"]).astype(float).where(s["down"] == 3)
    s["hit"] = s["text"].str.contains(r"\[", regex=True).astype(float)  # ESPN marks QB hits in brackets
    go_sit = s["down"].eq(4) & s["togo"].le(2) & s["yl100"].between(30, 70)
    # pace: seconds between consecutive neutral offensive plays in the same quarter
    s = s.sort_values(["event_id", "i"])
    gap = s.groupby(["event_id", "q"])["clock"].shift(1) - s["clock"]
    same_off = s.groupby(["event_id", "q"])["off"].shift(1) == s["off"]
    s["gap"] = gap.where(same_off & gap.between(5, 60) & s["neutral"])
    # fourth-and-short decisions: plays from scrimmage there (go) vs all plays there incl. punts and kicks
    q4 = p[p["down"].eq(4) & p["togo"].le(2) & p["yl100"].between(30, 70) & p["kind"].isin(["pass", "rush", "special"])
           & ~p["no_play"]]
    go = q4.assign(go=q4["kind"].isin(["pass", "rush"]).astype(float))
    rows = []
    for side, team in (("o", "off"), ("d", "def")):
        gb = s.groupby(["season", team])
        nb = s[s["neutral"]].groupby(["season", team])
        f = pd.DataFrame({
            "plays": gb.size(),
            "proe": nb["is_pass"].mean() - nb["xpass"].mean(),
            "deep": s[s["is_pass"] == 1].groupby(["season", team])["deep_f"].mean(),
            "shotgun": gb["shotgun"].mean(), "no_huddle": gb["no_huddle"].mean(),
            "pace": 60 / s.groupby(["season", team])["gap"].mean(),
            "outside": gb["outside_run"].mean(),
            "scramble": s[s["is_pass"] == 1].groupby(["season", team])["scramble"].mean(),
            "sack": s[s["is_pass"] == 1].groupby(["season", team])["sack"].mean(),
            "hits": s[s["is_pass"] == 1].groupby(["season", team])["hit"].mean(),
            "explosive": gb["expl"].mean(), "takeaway": gb["take"].mean(), "third": gb["conv"].mean(),
            "pass_sr": s[s["is_pass"] == 1].groupby(["season", team])["success"].mean(),
            "rush_sr": s[s["is_pass"] == 0].groupby(["season", team])["success"].mean(),
            "go4": go.groupby(["season", team])["go"].mean() if side == "o" else np.nan,
        })
        f.index.names = ["season", "team"]
        rows.append(f.add_prefix(side + "_"))
    out = rows[0].join(rows[1], how="outer").reset_index()
    return out


def standardize(ts: pd.DataFrame) -> pd.DataFrame:
    """Shrink each rate toward its season mean by play count, then z-score within the season."""
    z = ts[["season", "team"]].copy()
    for blk, feats in BLOCKS.items():
        side = "o" if blk == "offense" else "d"
        for f in feats:
            src = {"opp_proe": "proe", "opp_deep": "deep", "opp_scramble": "scramble", "opp_outside": "outside"}.get(f, f)
            col = f"{side}_{src}"
            if col not in ts:
                continue
            v = ts[col]
            mu = v.groupby(ts["season"]).transform("mean")
            n = ts[f"{side}_plays"].fillna(0)
            k = SHRINK if src not in ("go4",) else 400.0
            v = (v.fillna(mu) * n + mu * k) / (n + k) if src != "go4" else v.fillna(mu)
            sd = v.groupby(ts["season"]).transform("std").replace(0, np.nan)
            z[f"{blk}:{f}"] = ((v - v.groupby(ts["season"]).transform("mean")) / sd).fillna(0)
    return z


def fit(z: pd.DataFrame, first_season: int = 2009) -> dict:
    from sklearn.cluster import KMeans
    from sklearn.decomposition import FactorAnalysis
    model = {}
    zz = z[z["season"] >= first_season]
    for blk, feats in BLOCKS.items():
        cols = [f"{blk}:{f}" for f in feats if f"{blk}:{f}" in z]
        X = zz[cols].to_numpy(float)
        fa = FactorAnalysis(n_components=N_FACT, rotation="varimax", random_state=0).fit(X)
        L = fa.components_                   # factors x features
        # sign: make each factor's largest loading positive
        sgn = np.sign(L[np.arange(N_FACT), np.abs(L).argmax(1)])
        L = L * sgn[:, None]
        S = (X @ np.linalg.pinv(L)) if False else fa.transform(X) * sgn
        mu, sd = S.mean(0), S.std(0)
        Sn = (S - mu) / sd
        km = KMeans(N_ARCH, n_init=20, random_state=0).fit(Sn)
        model[blk] = {"features": cols, "loadings": L.round(4).tolist(), "fa_mean": fa.mean_.tolist(),
                      "noise": fa.noise_variance_.tolist(), "score_mu": mu.tolist(), "score_sd": sd.tolist(),
                      "sign": sgn.tolist(), "centroids": km.cluster_centers_.round(4).tolist()}
    (STYLE_DIR / "style_model.json").write_text(json.dumps(model, indent=1))
    from .model_cards import stamp
    stamp("style")
    return model


def scores(z: pd.DataFrame, model: dict) -> pd.DataFrame:
    """Factor scores (standardized) and archetype for every team-season."""
    out = z[["season", "team"]].copy()
    for blk, m in model.items():
        X = z[m["features"]].to_numpy(float)
        L = np.array(m["loadings"])
        psi = np.array(m["noise"])
        # FactorAnalysis.transform with the stored parameters (loadings are sign-adjusted already)
        Ih = np.eye(L.shape[0])
        Wpsi = L / psi
        cov_z = np.linalg.inv(Ih + Wpsi @ L.T)
        S = (X - np.array(m["fa_mean"])) @ Wpsi.T @ cov_z
        S = (S - np.array(m["score_mu"])) / np.array(m["score_sd"])
        C = np.array(m["centroids"])
        arch = ((S[:, None, :] - C[None]) ** 2).sum(-1).argmin(1)
        for k in range(S.shape[1]):
            out[f"{blk}_f{k}"] = S[:, k]
        out[f"{blk}_arch"] = arch
    return out


def names() -> dict:
    p = STYLE_DIR / "style_names.json"
    return json.loads(p.read_text()) if p.exists() else {}
