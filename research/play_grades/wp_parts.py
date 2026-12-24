"""The win probability formula: which of its parts earn their place once it's averaged with the trees, and how big its
share should be. Plays from 2016 to 2025, each season forecast by models fit on earlier ones.
usage: HIKE2VEC_LEAGUE=cfb python research/play_grades/wp_parts.py STATE.pkl"""
import json
import sys

import numpy as np
from lib import load
from scipy.special import expit, logit, ndtr

from hike2vec import winprob as W
from hike2vec.config import ARTIFACTS, COLLEGE

st = load(sys.argv[1])
pre = W.pregame_margins()
P = st["P"][(st["P"]["season"] >= W.FIRST) & st["P"]["event_id"].isin(pre.index)]
F = W.frame(P, st["G"], pre)
F = F[F["won"].notna() & (F["ot"].eq(0) if COLLEGE else True)]      # college overtime has its own model
F = F.sort_values("season", kind="stable").reset_index(drop=True)      # game ids aren't in season order in college
test = [s for s in sorted(F["season"].unique()) if s >= W.FIRST_TEST]
k = (F["season"] >= W.FIRST_TEST).to_numpy()
y, games, season = F.loc[k, "won"].to_numpy(), F.loc[k, "event_id"], F.loc[k, "season"].to_numpy()
sigma = json.loads((ARTIFACTS / "blend.json").read_text())["sigma"]


def formula(**fixed) -> np.ndarray:
    """The formula's season-ahead forecasts, with some of its numbers held at a value."""
    keep, W.FORM_BOUNDS = W.FORM_BOUNDS, {**W.FORM_BOUNDS, **{c: (v, v) for c, v in fixed.items()}}
    try:
        return np.concatenate([W.formula(F[F["season"] == s], W.fit_formula(F[F["season"] < s])) for s in test])
    finally:
        W.FORM_BOUNDS = keep


def change(p, q) -> str:
    """Log loss of p minus log loss of q, with a 95 percent interval from redrawing whole games."""
    d = W._ll(y, p) - W._ll(y, q)
    g = np.unique(games, return_inverse=True)[1]
    tot, n = np.bincount(g, d), np.bincount(g)
    ix = np.random.default_rng(0).integers(0, len(n), (1000, len(n)))
    m = tot[ix].sum(1) / n[ix].sum(1)
    by = [d[season == s].mean() for s in test]
    return f"{d.mean():+.5f} [{np.quantile(m, 0.025):+.5f}, {np.quantile(m, 0.975):+.5f}], lower in {np.sum(np.array(by) < 0)} of {len(by)} seasons"


if __name__ == "__main__":
    trees = np.concatenate([W.fit(F[F["season"] < s]).decision_function(F.loc[F["season"] == s, W.FEATURES].to_numpy(float)) for s in test])
    z = formula()
    full = W.mix(trees, z)
    print(f"{len(y):,} plays. Average: {W._ll(y, full).mean():.5f}, trees {W._ll(y, expit(trees)).mean():.5f}, formula {W._ll(y, ndtr(z)).mean():.5f}")
    print("  the average, against the trees:", change(full, expit(trees)))
    for w in (0.3, 0.4, 0.5, 0.7, 0.8):
        print(f"  a {w:.0%} share for the formula, against {W.MIX:.0%}:", change(W.mix(trees, z, w), full))
    for nm, c in {"success rate": "success", "the lead so far": "lead", "the second-half kickoff": "recv2", "the kneel clock": "kneel"}.items():
        print(f"  without {nm}:", change(W.mix(trees, formula(**{c: 0.0})), full), flush=True)
