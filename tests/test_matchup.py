"""The Matchups page (docs/assets/js/model.js) rebuilds the game models' inputs in the browser. Its linX has to give the
same columns as Linear._X, in the order of Linear.names, and its totX the same as Total._X."""
import json
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from hike2vec import model

APP = Path(__file__).resolve().parents[1] / "docs" / "assets" / "js" / "model.js"
STATS = ["pts_o", "pts_d", "epa_o", "epa_d", "p_pts_o", "p_pts_d", "p_epa_o", "p_epa_d", "elo", "elo_season", "kal", "play",
         "scoring", "pace", "exp", "qb_val", "qb_delta", "qb_new", "rest", "travel", "talent", "roster", "locked", "gp"]
NFL, COLLEGE = {"ros": True, "lock": True}, {"stats": ("pts", "p_epa"), "tal": True, "exp": True, "new": True}


def js_function(name: str) -> str:
    m = re.search(rf"\nfunction {name}\(.*?\n}}\n", APP.read_text(), re.S)
    assert m, f"{name} not found in model.js"
    return m.group(0)


def in_browser(model_json: dict, name: str, *args):
    js = (f"const MODEL = {json.dumps(model_json)};\n{js_function(name)}\n"
          f"console.log(JSON.stringify({name}({', '.join(json.dumps(a) for a in args)})));")
    return json.loads(subprocess.run(["node", "-e", js], check=True, capture_output=True, text=True).stdout)


@pytest.fixture(autouse=True)
def league(request, monkeypatch):
    """Use the league's own list of inputs, whichever league the tests run in."""
    flags = request.node.callspec.params.get("flags") if hasattr(request.node, "callspec") else None
    monkeypatch.setattr(model, "COLLEGE", flags is COLLEGE or "experience" in request.node.name)


def linear(**flags) -> model.Linear:
    lin = model.Linear()
    lin.stats, lin.wx = flags.get("stats", ()), flags.get("wx", [])
    lin.tal, lin.exp, lin.new, lin.ros, lin.lock = (flags.get(k, False) for k in ("tal", "exp", "new", "ros", "lock"))
    return lin


def matchup(seed: int, **ctx):
    """Two made-up teams, as the vectors the browser gets and as a one-row table."""
    rng = np.random.default_rng(seed)
    A, B = ({c: float(v) for c, v in zip(STATS, rng.normal(size=len(STATS)))} for _ in "ab")
    A["gp"], B["gp"], A["locked"], B["locked"] = 7.0, 8.0, 0.0, 0.0   # made-up games never have a locked seed
    t = pd.DataFrame([{**{f"a_{k}": v for k, v in A.items()}, **{f"b_{k}": v for k, v in B.items()}, **ctx}])
    return A, B, t


@pytest.mark.parametrize("flags", [{}, NFL, COLLEGE])
def test_names_match_columns(flags):
    lin = linear(**flags)
    _, _, t = matchup(0, home=1.0, playoff=0.0, wk=9)
    assert len(lin.names()) == lin._X(t).shape[1]
    assert ("d_elo_season" in lin.names()) == ("d_qb_new" in lin.names()) == (flags is COLLEGE)


@pytest.mark.skipif(not shutil.which("node"), reason="needs node")
@pytest.mark.parametrize("flags", [NFL, COLLEGE, {}])
def test_browser_inputs_match_python(flags):
    lin = linear(**flags)
    A, B, t = matchup(1, home=1.0, playoff=0.0, wk=9)
    want = lin._X(t)[0]
    assert in_browser({"g_div": 12.0, "lin": {"names": lin.names()}}, "linX", A, B, 1, 0, 9) == pytest.approx(want.tolist())


@pytest.mark.skipif(not shutil.which("node"), reason="needs node")
def test_experience_waits_until_both_teams_have_played():
    lin = linear(**COLLEGE)
    A, B, t = matchup(2, home=0.0, playoff=0.0, wk=1)
    B["exp"], t["b_exp"] = None, np.nan
    i = lin.names().index("d_exp")
    assert lin._X(t)[0][i] == 0
    assert in_browser({"g_div": 12.0, "lin": {"names": lin.names()}}, "linX", A, B, 0, 0, 1)[i] == 0


@pytest.mark.skipif(not shutil.which("node"), reason="needs node")
def test_browser_total_inputs_match_python():
    tot = model.Total()
    tot.wx = []
    A, B, t = matchup(3, lg_total=45.0)
    want = tot._X(t)[0].tolist()
    assert in_browser({"g_div": 12.0, "lg_total": 45.0, "total": {"names": model.TOTAL_NAMES}}, "totX", A, B) == pytest.approx(want)
