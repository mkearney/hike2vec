"""4th downs (hike2vec/fourth.py): the three prices, and the browser's copy of the math (docs/assets/js/fourth.js)."""
import json
import re
import shutil
import subprocess

import numpy as np
import pandas as pd
import pytest

from hike2vec import epa, fourth, winprob
from tests.test_winprob import JS

COLS = ["q", "clock", "diff", "pre", "togo", "yl100", "to_pos", "to_def", "home", "recv2", "sr"]


@pytest.fixture(scope="module")
def models():
    r, model, ep = fourth.rates(), winprob.load(), epa.load_model()
    if r is None or model is None or ep is None:
        pytest.skip("no fitted models")
    return r, model, ep


def downs(**k) -> pd.DataFrame:
    """4th and 1 at midfield, tied, early in the third quarter, with anything in ``k`` changed."""
    base = {"q": 3, "clock": 800, "diff": 0, "pre": 0, "togo": 1, "yl100": 50, "to_pos": 3, "to_def": 3, "home": 1, "recv2": 0, "sr": 0}
    n = max([len(v) for v in k.values() if isinstance(v, list)] or [1])
    return pd.DataFrame({c: v if isinstance(v, list) else [v] * n for c, v in {**base, **k}.items()}).astype(float)


def test_prices_make_football_sense(models):
    p = fourth.price(downs(togo=[1, 4, 10, 20]), *models)
    assert (np.diff(p["go"]) < 0).all() and (np.diff(p["p_go"]) < 0).all()      # a longer try is worth less
    assert p["go"][0] > p["punt"][0] and p["go"][3] < p["punt"][3]
    assert p["fg"].isna().all()                                                  # 68 yards is out of range
    k = fourth.price(downs(yl100=[5, 20, 35, 45], togo=5), *models)
    assert (np.diff(k["p_fg"]) < 0).all() and k["punt"].isna().tolist() == [True, True, False, False]


def test_the_end_of_the_game_and_the_half(models):
    # down 3 or tied with seconds left: a field goal ties or wins it, and only a conversion helps a team down 7
    p = fourth.price(downs(q=4, clock=4, yl100=20, togo=8, diff=[0, -3, -4, 1]), *models)
    assert p["fg"][0] == pytest.approx(p["p_fg"][0] + (1 - p["p_fg"][0]) / 2) and p["fg"][1] == pytest.approx(p["p_fg"][1] / 2)
    assert p["fg"][2] == 0 and p["go"][2] > 0 and p["fg"][3] == 1
    # out of time in the half: a kick beats a failed try, and it's better to be due the second half's kickoff
    h = fourth.price(downs(q=2, clock=3, yl100=20, togo=15, recv2=[0, 1]), *models)
    assert (h["fg"] > h["go"]).all() and h["fg"][1] > h["fg"][0]


def test_choices_and_cost():
    F = pd.DataFrame([("pass", "(Shotgun) A.Back pass incomplete"), ("special", "B.Leg punts 45 yards"), ("special", "C.Toe 40 yard field goal is GOOD"),
                      ("rush", "A.Back kneels to DAL 40"), ("penalty", "PENALTY on DAL, False Start, 5 yards, No Play."), ("special", "B.Leg punt is BLOCKED by D.End")],
                     columns=["kind", "text"]).assign(down=4.0, q=4.0)
    d = fourth.choices(F)
    assert d["did"].tolist() == ["go", "punt", "fg", "punt"]
    d = fourth.call(d.assign(go=[.50, .50, .50, .515], fg=[.55, np.nan, .40, np.nan], punt=[np.nan, .45, .42, .50]))
    assert d["cost"].round(3).tolist() == [.05, .05, .08, 0]                     # the last is a toss-up


def test_fit_reads_the_rates_from_the_plays():
    rng, rows = np.random.default_rng(0), []
    for g in range(400):
        yl, togo = float(rng.integers(20, 60)), float(rng.integers(1, 8))
        ok = rng.random() < 0.6
        rows += [(g, 4, togo, yl, "a", "rush", "A.Back up the middle", 0), (g, 1, 10, yl - togo - 3 if ok else 100 - yl, "a" if ok else "b", "rush", "run", 0)]
        kick, good = float(rng.integers(5, 40)), rng.random() < 0.8
        rows += [(g, 4, 5, kick, "a", "special", f"C.Toe {kick + 18:.0f} yard field goal is {'GOOD' if good else 'No Good'}", 3 if good else 0), (g, 1, 10, 70, "b", "rush", "run", 0)]
        punt = float(rng.integers(40, 95))
        rows += [(g, 4, 9, punt, "a", "special", "B.Leg punts 40 yards", 0), (g, 1, 10, min(100 - punt + 40, 90), "b", "rush", "run", 0)]
    F = pd.DataFrame(rows, columns=["event_id", "down", "togo", "yl100", "off", "kind", "text", "pts"]).assign(q=1.0, half=1, season=2025)
    n = F.shift(-1)
    same = n["event_id"] == F["event_id"]
    F = F.assign(n_own=same & (n["off"] == F["off"]), n_down=n["down"].where(same), n_yl=n["yl100"].where(same))
    r = fourth.fit(F)
    assert r["extra"] == [[3] * 5] * 2 and r["start"] == pytest.approx(70, abs=1)
    assert 1 / (1 + np.exp(-(r["conv"][0] + fourth._conv_x([4], [40]) @ r["conv"][1:]))) == pytest.approx(0.6, abs=0.08)
    assert 1 / (1 + np.exp(-(r["fg"][0] + fourth._fg_x([22]) @ r["fg"][1:]))) == pytest.approx(0.8, abs=0.08)


@pytest.mark.skipif(not shutil.which("node"), reason="no node")
def test_browser_copy_matches(models):
    rng, n = np.random.default_rng(1), 400
    d = pd.DataFrame({"q": rng.integers(1, 5, n), "clock": np.where(rng.random(n) < 0.3, rng.integers(0, 10, n), rng.integers(0, 901, n)),
                      "diff": rng.integers(-17, 18, n), "pre": rng.normal(0, 6, n), "togo": rng.integers(1, 20, n), "yl100": rng.integers(1, 100, n),
                      "to_pos": rng.integers(0, 4, n), "to_def": rng.integers(0, 4, n), "home": rng.choice([0, .5, 1], n), "recv2": 0,
                      "sr": rng.normal(0, .8, n)}).astype(float)
    d["togo"], d["recv2"] = np.minimum(d["togo"], d["yl100"]), np.where(d["q"] <= 2, rng.integers(0, 2, n), 0)
    want = fourth.price(d, *models)
    util, live, js = ((JS / f"{f}.js").read_text() for f in ("util", "live", "fourth"))
    helpers = "\n".join(re.search(rf"^const {k} = .*$", util, re.M).group(0) for k in ("clamp", "erf", "Phi"))
    code = live[live.index("function forest(m, x)"):live.index("// plays that count toward a team's rates")]
    js = re.sub(r"^(import|export) .*$", "", js, flags=re.M)
    s = [dict(zip(("q", "clock", "diff", "pre", "togo", "yl", "toPos", "toDef", "home", "recv2", "sr"), r), down=4) for r in d[COLS].to_numpy().tolist()]
    run = (f"const CFB = false, LIVE = {winprob.LIVE_PATH.read_text()};\n{helpers}\n{code}\n{js}\n"
           f"console.log(JSON.stringify({json.dumps(s)}.map(price)));")
    got = pd.DataFrame(json.loads(subprocess.run(["node"], input=run, check=True, capture_output=True, text=True).stdout)).astype(float)
    for k in ("go", "fg", "punt"):
        assert (got[k].isna() == want[k].isna()).all()
        off = np.abs(got[k] - want[k]).dropna()
        assert off.quantile(0.95) < 1e-4 and off.max() < 3e-3, k      # a rounded split can send one state down another branch


def test_season_adds_up_each_teams_calls(models):
    from tests.test_wpa import _game, _row
    # KC punts on 4th and 1 at midfield, then DEN goes for it there and gets it
    P, G = _game([_row("1", 3, 800, 4, 1, 50, "special", "B.Leg punts 40 yards to DEN 10", 0, 0), _row("2", 3, 790, 1, 10, 90, "rush", "J.Back up the middle", 0, 0),
                  _row("2", 3, 700, 4, 1, 50, "rush", "J.Back up the middle for 3 yards", 0, 0), _row("2", 3, 660, 1, 10, 47, "rush", "J.Back left end", 0, 0)])
    t = fourth.season(P, G, pd.Series({"9": 3.0}))
    assert t["1"] == {"n": 1, "cost": t["1"]["cost"], "should": 1, "went": 0} and t["1"]["cost"] >= fourth.TOSS_UP
    assert t["2"] == {"n": 1, "cost": 0.0, "should": 1, "went": 1}
    assert fourth.season(P, G, pd.Series({"8": 0.0})) == {}
