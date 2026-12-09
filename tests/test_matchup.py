"""The Matchups page (docs/assets/js/model.js) rebuilds the linear model's inputs in the browser. Its linX has to give the same
columns as Linear._X, in the order of Linear.names, including the inputs added after the first sixteen."""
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
STATS = ["pts_o", "pts_d", "epa_o", "epa_d", "p_pts_o", "p_pts_d", "p_epa_o", "p_epa_d",
         "elo", "kal", "qb_val", "qb_delta", "rest", "travel", "talent", "roster", "locked", "gp"]


def lin_x_source() -> str:
    m = re.search(r"\nfunction linX\(.*?\n}\n", APP.read_text(), re.S)
    assert m, "linX not found in model.js"
    return m.group(0)


def linear(**flags) -> model.Linear:
    lin = model.Linear()
    lin.wx, lin.tal, lin.ros, lin.lock = flags.get("wx", []), flags.get("tal", False), flags.get("ros", False), flags.get("lock", False)
    return lin


@pytest.mark.parametrize("flags", [{}, {"ros": True, "lock": True}, {"tal": True}])
def test_names_match_columns(flags):
    lin = linear(**flags)
    rng = np.random.default_rng(0)
    t = pd.DataFrame({f"{s}_{c}": rng.normal(size=3) for s in "ab" for c in STATS})
    t["home"], t["playoff"], t["wk"] = 1.0, 0.0, 9
    assert len(lin.names()) == lin._X(t).shape[1]


@pytest.mark.skipif(not shutil.which("node"), reason="needs node")
@pytest.mark.parametrize("flags", [{"ros": True, "lock": True}, {"tal": True}, {}])
def test_browser_inputs_match_python(flags):
    lin = linear(**flags)
    rng = np.random.default_rng(1)
    A = {c: float(v) for c, v in zip(STATS, rng.normal(size=len(STATS)))}
    B = {c: float(v) for c, v in zip(STATS, rng.normal(size=len(STATS)))}
    A["gp"], B["gp"], A["locked"], B["locked"] = 7.0, 8.0, 0.0, 0.0   # made-up games never have a locked seed
    wk, home, playoff = 9, 1, 0
    t = pd.DataFrame([{**{f"a_{k}": v for k, v in A.items()}, **{f"b_{k}": v for k, v in B.items()},
                       "home": float(home), "playoff": float(playoff), "wk": wk}])
    want = lin._X(t)[0]
    js = (f"const MODEL = {json.dumps({'g_div': 12.0, 'lin': {'names': lin.names()}})};\n{lin_x_source()}\n"
          f"console.log(JSON.stringify(linX({json.dumps(A)}, {json.dumps(B)}, {home}, {playoff}, {wk})));")
    got = json.loads(subprocess.run(["node", "-e", js], check=True, capture_output=True, text=True).stdout)
    assert got == pytest.approx(want.tolist())
