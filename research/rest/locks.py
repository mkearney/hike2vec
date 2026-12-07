"""Which NFL teams had their playoff seed settled before the last regular-season week, 2012 to 2025.

For each season, every game before the last week counts as played, and hike2vec.playoffs.settled seeds every
win/loss combination of the last week's games. Writes research/rest/locks.csv: season, team, and status (locked:
the same playoff seed in every combination; out: out of the playoffs in every one; open: anything else).
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from hike2vec import playoffs as P  # noqa: E402

bt = pd.read_pickle(ROOT / "artifacts/nfl/backtest.pkl")
g = bt[bt["stype"] == 2].rename(columns={"a_team": "home_id", "b_team": "away_id"})
g["home_id"], g["away_id"] = g["home_id"].astype(str), g["away_id"].astype(str)
rows = []
for S, d in g.groupby("season"):
    last = d["wk"].max()
    st = P.settled(d[d["wk"] < last], d[d["wk"] == last], int(S))
    for t in P.TEAMS:
        s = st.get(t)
        rows.append({"season": int(S), "team": t, "status": "open" if s is None else "out" if s == 0 else "locked",
                     "seed": s if s else None})
    print(f"  {S}: locked seeds {sorted(s for s in st.values() if s)}, {sum(s == 0 for s in st.values())} out")
pd.DataFrame(rows).to_csv(Path(__file__).with_name("locks.csv"), index=False)
