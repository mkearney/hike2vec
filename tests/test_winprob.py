"""In-game win probability (hike2vec/winprob.py): the features, the timeout parser, and the browser copy of the models
(artifacts/nfl/live_model.json), which has to give the same answers as the fitted models it came from."""
import hashlib
import json
import pickle
import re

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
    }).assign(diff_time=lambda d: W.diff_time(d["diff"], d["gsec"], d["ot"]))


def test_browser_copy_matches_the_fitted_models(models):
    spec, wp, ep = models
    assert spec["wp"]["features"] == W.FEATURES and spec["ep"]["features"] == W.EP_FEATURES
    X = _rows(300, np.random.default_rng(0))[W.FEATURES].to_numpy()
    want = wp.predict_proba(X)[:, 1]
    got = 1 / (1 + np.exp(-W.forest_predict(spec["wp"], X)))
    assert np.abs(got - want).max() < 1e-4
    from hike2vec import epa
    d = _rows(300, np.random.default_rng(2))
    Xe = epa._X(d["down"], d["togo"], d["yl100"], d["hsec"])
    assert np.abs(W.forest_predict(spec["ep"], Xe) - ep.predict(Xe)).max() < 1e-4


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
    p = wp.predict_proba(base[W.FEATURES].to_numpy())[:, 1]
    assert p[0] < p[1] < p[2]


# ------------------------------------------------------------------ college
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
    X = _rows(300, np.random.default_rng(3))[W.FEATURES].to_numpy()
    got = 1 / (1 + np.exp(-W.forest_predict(spec["wp"], X)))
    assert np.abs(got - wp.predict_proba(X)[:, 1]).max() < 1e-4
    from hike2vec import epa
    d = _rows(300, np.random.default_rng(4))
    Xe = epa._X(d["down"], d["togo"], d["yl100"], d["hsec"])
    assert np.abs(W.forest_predict(spec["ep"], Xe) - ep.predict(Xe)).max() < 1e-4
    assert spec["ep"]["id"] == hashlib.sha1((root / "ep_model.pkl").read_bytes()).hexdigest()[:12]
