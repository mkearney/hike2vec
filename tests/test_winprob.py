"""In-game win probability (hike2vec/winprob.py): the features, the timeout parser, and the browser copy of the models
(artifacts/nfl/live_model.json), which has to give the same answers as the fitted models it came from, run through the
browser's own code (docs/assets/js/live.js)."""
import hashlib
import json
import pickle
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from hike2vec import winprob as W


def test_game_secs_counts_down_regulation_and_overtime():
    assert W.game_secs([1, 2, 3, 4], [900, 900, 0, 15]).tolist() == [3600, 2700, 900, 15]
    assert W.game_secs([5], [600]).tolist() == [600]


def test_diff_time_grows_as_the_game_runs_out():
    early, late = W.diff_time([7, 7], [3500, 60], [0, 0])
    assert 0 < early < late
    assert W.diff_time([3], [3600], [1])[0] == pytest.approx(3 * np.exp(4))   # overtime counts as fully played


def test_timeouts_count_per_team_and_reset_at_the_half():
    games = pd.DataFrame({"event_id": [1], "home_abbr": ["KC"], "away_abbr": ["LAR"]})
    p = pd.DataFrame({"event_id": [1] * 5, "half": [1, 1, 1, 2, 2],
                      "text": ["run", "Timeout #1 by KC at 05:00.", "pass", "Timeout #1 by LA at 12:00.", "run"]})
    used_h, used_a = W.timeouts(p, games)
    assert used_h.tolist() == [0, 0, 1, 0, 0]    # counted from the play after the timeout
    assert used_a.tolist() == [0, 0, 0, 0, 1]    # "LA" is the Rams' old abbreviation


@pytest.fixture(scope="module")
def models():
    from hike2vec import epa
    if not (W.LIVE_PATH.exists() and W.WP_PATH.exists() and epa.EP_PATH.exists()):
        pytest.skip("no trained win probability model")
    spec = json.loads(W.LIVE_PATH.read_text())
    wp = pickle.loads(W.WP_PATH.read_bytes())
    ep = pickle.loads(epa.EP_PATH.read_bytes())
    return spec, wp, ep


def _rows(n, rng):
    gsec = rng.uniform(0, 3600, n)
    return pd.DataFrame({
        "diff": rng.integers(-21, 22, n).astype(float), "pre": rng.normal(0, 6, n), "diff_time": 0.0,
        "ep": rng.uniform(-2, 6, n), "gsec": gsec, "hsec": gsec % 1800, "down": rng.integers(1, 5, n).astype(float),
        "togo": rng.integers(1, 20, n).astype(float), "yl100": rng.integers(1, 100, n).astype(float),
        "to_pos": rng.integers(0, 4, n).astype(float), "to_def": rng.integers(0, 4, n).astype(float),
        "home": rng.choice([0.0, 0.5, 1.0], n), "recv2": rng.integers(0, 2, n).astype(float), "ot": 0.0,
        "sr": rng.normal(0, 0.8, n),
    }).assign(diff_time=lambda d: W.diff_time(d["diff"], d["gsec"], d["ot"]))


JS = Path(__file__).resolve().parents[1] / "docs" / "assets" / "js"


def in_browser(spec: dict, rows: pd.DataFrame) -> np.ndarray:
    """Win probability from the browser's own code (live.js): its wpOf, with what it needs from util.js."""
    util, live = (JS / "util.js").read_text(), (JS / "live.js").read_text()
    names = ("clamp", "erf", "Phi")
    helpers = "\n".join(re.search(rf"^const {n} = .*$", util, re.M).group(0) for n in names)
    code = live[live.index("function forest(m, x)"):live.index("// plays that count toward a team's rates")]
    q = np.where(rows["ot"] > 0, 5, 4 - np.minimum(rows["gsec"] // 900, 3)).astype(int)
    clock = np.where(rows["ot"] > 0, rows["gsec"], rows["gsec"] - 900 * (4 - np.clip(q, 1, 4)))
    states = [{"diff": r.diff, "pre": r.pre, "q": int(q_), "clock": c, "down": r.down, "togo": r.togo, "yl": r.yl100, "toPos": r.to_pos,
               "toDef": r.to_def, "home": r.home, "recv2": r.recv2, "sr": r.sr}
              for r, q_, c in zip(rows.itertuples(), q, clock)]
    js = f"const CFB = false, LIVE = {json.dumps(spec)};\n{helpers}\n{code}\nconsole.log(JSON.stringify({json.dumps(states)}.map(wpOf)));"
    return np.array(json.loads(subprocess.run(["node"], input=js, check=True, capture_output=True, text=True).stdout))


def check_copy(spec, wp, ep, seed):
    from hike2vec import epa
    F = _rows(300, np.random.default_rng(seed))
    F["ep"] = ep.predict(epa._X(F["down"], F["togo"], F["yl100"], F["hsec"]))       # as the browser works it out
    assert spec["wp"]["features"] == W.FEATURES and spec["ep"]["features"] == W.EP_FEATURES
    assert spec["wp"]["form"] == wp.form and spec["wp"]["share"] == wp.share
    X = F[W.INPUTS].to_numpy()
    assert np.abs(W.forest_predict(spec["wp"], X) - wp.trees.decision_function(X[:, :len(W.FEATURES)])).max() < 1e-3
    d = _rows(300, np.random.default_rng(seed + 1))
    Xe = epa._X(d["down"], d["togo"], d["yl100"], d["hsec"])
    assert np.abs(W.forest_predict(spec["ep"], Xe) - ep.predict(Xe)).max() < 1e-4
    if shutil.which("node"):
        assert np.abs(in_browser(spec, F) - wp.predict_proba(X)[:, 1]).max() < 1e-4


def test_browser_copy_matches_the_fitted_models(models):
    check_copy(*models, seed=0)


def test_browser_copy_names_the_ep_model_it_was_built_on(models):
    from hike2vec import epa
    spec, _, _ = models
    assert spec["ep"]["id"] == epa.model_id()


def test_a_refit_ep_model_means_win_probability_is_not_ready(tmp_path, monkeypatch):
    from hike2vec import epa
    monkeypatch.setattr(epa, "EP_PATH", tmp_path / "ep_model.pkl")
    monkeypatch.setattr(W, "LIVE_PATH", tmp_path / "live_model.json")
    monkeypatch.setattr(W, "WP_PATH", tmp_path / "wp_model.pkl")
    epa.EP_PATH.write_bytes(b"first fit")
    W.WP_PATH.write_bytes(b"wp")
    W.LIVE_PATH.write_text(json.dumps({"ep": {"id": epa.model_id()}}))
    assert W.ready()
    epa.EP_PATH.write_bytes(b"second fit")
    assert not W.ready()
    W.LIVE_PATH.write_text(json.dumps({"ep": {}}))      # a copy from before the fingerprint
    assert not W.ready()


def test_win_probability_rises_with_the_lead(models):
    _, wp, _ = models
    base = _rows(1, np.random.default_rng(1)).iloc[[0] * 3].reset_index(drop=True)
    base["diff"] = [-7.0, 0.0, 7.0]
    base["diff_time"] = W.diff_time(base["diff"], base["gsec"], base["ot"])
    p = wp.predict_proba(base[W.INPUTS].to_numpy())[:, 1]
    assert p[0] < p[1] < p[2]


# ------------------------------------------------------------------ the formula
def _state(**kw):
    s = {"diff": 0, "pre": 0, "ep": 0, "gsec": 1800, "down": 1, "to_def": 3, "recv2": 0, "ot": 0, "sr": 0, **kw}
    return {k: np.array([float(v)]) for k, v in s.items()}


def test_formula_is_even_when_everything_is_and_flips_with_the_teams():
    z = lambda **kw: W.formula(_state(**kw), W.FORM0)[0]  # noqa: E731
    assert z() == 0
    a = dict(diff=-3, pre=4, ep=1.5, sr=0.6)
    assert z(**a) == pytest.approx(-z(**{k: -v for k, v in a.items()}))
    assert z(diff=3, gsec=600) > z(diff=3, gsec=2400) > 0             # a lead is safer with less time left
    assert z(pre=7, gsec=3500) > z(pre=7, gsec=300) > 0               # and the pregame forecast matters less
    assert z(sr=1) > 0


def test_formula_knows_when_a_team_can_kneel():
    z = lambda **kw: W.formula(_state(diff=3, gsec=110, **kw), W.FORM0)[0]  # noqa: E731
    assert z(down=1, to_def=0) > z(down=1, to_def=3) > z(down=4, to_def=3)
    behind = lambda n: W.formula(_state(diff=-3, gsec=110, to_def=n), W.FORM0)[0]  # noqa: E731
    assert behind(0) == behind(3)                                     # a team that's behind can't


def test_formula_fit_finds_the_numbers_behind_made_up_games():
    rng = np.random.default_rng(5)
    F = _rows(40_000, rng)
    F["pre"] = rng.normal(0, 6, len(F))
    truth = {**W.FORM0, "sd": 18.0, "pre": 1.4}
    F["won"] = (rng.random(len(F)) < W.ndtr(W.formula(F, truth))).astype(float)
    got = W.fit_formula(F)
    assert got["sd"] == pytest.approx(18.0, rel=0.1) and got["pre"] == pytest.approx(1.4, rel=0.15)


def test_success_rates_count_only_the_plays_so_far():
    p = pd.DataFrame({"event_id": "g", "kind": ["rush", "pass", "rush", "rush", "special", "pass"], "off": list("HHAHAA"),
                      "home_id": "H", "epa": [0.5, -0.2, 0.3, 0.4, 1.0, -1.0], "kneel": [False] * 3 + [True] + [False] * 2,
                      "spike": False, "no_play": False}).assign(success=lambda d: (d["epa"] > 0).astype(float))
    rate = lambda k, n: (k + 9) / (n + 20)  # noqa: E731
    want = [0, rate(1, 1) - rate(0, 0), rate(1, 2) - rate(0, 0), *[rate(1, 2) - rate(1, 1)] * 3]   # no kneels, no kicks
    assert W.success_gap(p) == pytest.approx(10 * np.array(want))


# ------------------------------------------------------------------ college
def test_success_rates_can_be_left_out(models):
    # win probability added is measured on the state of the game alone: 14 inputs, or plays that haven't been graded
    _, wp, _ = models
    F = _rows(50, np.random.default_rng(2))
    alone = wp.predict_proba(F[W.FEATURES].to_numpy())
    assert alone == pytest.approx(wp.predict_proba(F.assign(sr=0.0)[W.INPUTS].to_numpy()))
    assert np.abs(alone - wp.predict_proba(F[W.INPUTS].to_numpy())).max() > 0.001
    assert W.success_gap(pd.DataFrame({"off": ["1", "2"], "home_id": ["1", "1"]})).tolist() == [0, 0]


def test_college_timeout_callers_match_by_name():
    home, away = {"texas", "texaslonghorns", "tex", "longhorns"}, {"georgia", "georgiabulldogs", "uga", "bulldogs"}
    assert W.caller_side("texas", home, away) == "h"
    assert W.caller_side("uga", home, away) == "a"
    ewu = {"easternmichigan", "emu", "easternmichiganeagles"}
    assert W.caller_side(W.norm("EASTRN MICHIGAN"), ewu, {"ballstate", "ball"}) == "h"   # stats crews shorten names
    assert W.caller_side("", home, away) is None
    assert W.caller_side("zzzz", home, away) is None


def test_college_timeouts_count_per_team(monkeypatch):
    monkeypatch.setattr(W, "college_names", lambda: {"251": {"texas", "tex"}, "61": {"georgia", "uga"}})
    games = pd.DataFrame({"event_id": [1], "home_id": ["61"], "away_id": ["251"], "home_abbr": ["UGA"], "away_abbr": ["TEX"]})
    p = pd.DataFrame({"event_id": [1] * 5, "half": [1, 1, 1, 1, 2],
                      "text": ["run", "Timeout Texas, clock 02:00", "Timeout GEORGIA, clock 00:38.", "pass", "run"]})
    used_h, used_a = W.timeouts(p, games, college=True)
    assert used_a.tolist() == [0, 0, 1, 1, 0]
    assert used_h.tolist() == [0, 0, 0, 1, 0]
    m = re.match(W.RE_TIMEOUT_C, "Timeout MIAMI (OH), clock 00:38")
    assert m and W.norm(m.group(1)) == "miamioh"


def test_college_browser_copy_matches_the_fitted_model():
    root = W.ARTIFACTS.parent / "cfb"
    if not ((root / "live_model.json").exists() and (root / "wp_model.pkl").exists()):
        pytest.skip("no college win probability model")
    spec = json.loads((root / "live_model.json").read_text())
    wp = pickle.loads((root / "wp_model.pkl").read_bytes())
    ep = pickle.loads((root / "ep_model.pkl").read_bytes())
    check_copy(spec, wp, ep, seed=3)
    assert spec["ep"]["id"] == hashlib.sha1((root / "ep_model.pkl").read_bytes()).hexdigest()[:12]
