"""Run the site's own pipeline on the cached data and save its tables for the other scripts here, instead of publishing.
usage: HIKE2VEC_LEAGUE=cfb python research/play_grades/build.py OUT.pkl [REPO]
REPO is another checkout of this repository (with data/ linked in), to compare two versions of the code."""
import pickle
import shutil
import sys
import tempfile
from pathlib import Path

OUT = Path(sys.argv[1])
sys.path.insert(0, sys.argv[2] if len(sys.argv) > 2 else str(Path(__file__).resolve().parents[2]))
from hike2vec import export, pipeline  # noqa: E402

KEEP = ("G", "P", "T", "M_ahead", "meta", "S_now", "members")
export.publish = lambda st: OUT.write_bytes(pickle.dumps({k: st.get(k) for k in KEEP}))
pipeline.LINES = Path(shutil.copy(pipeline.LINES, tempfile.mkdtemp()))      # the run rewrites this file, so give it a copy
pipeline.run("publish")
