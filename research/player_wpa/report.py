"""How well win probability added holds up for each role, from build.py's output, next to EPA on the same plays: the
split-half correlation within a season, the season-to-season correlation, how closely WPA follows EPA, and how many
plays a rate needs before it's half signal. Also writes this season's and career tables per role as CSV.
usage: python research/player_wpa/report.py [IN] [OUT]   (defaults /tmp/player_wpa for both)

Rates are points (percentage points of win probability) per play, or per game for defenders, who get credit on only
a few plays a game and none for the rest. Steadied rates add K plays (games) at the role's league rate, where K is
the number the within-season split-half implies."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

IN = Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/player_wpa")
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else IN)
OUT.mkdir(parents=True, exist_ok=True)
R = pd.read_parquet(IN / "credits.parquet")
G = pd.read_parquet(IN / "games.parquet")
names = pd.read_parquet(IN / "names.parquet")["name"]
S = int(R["season"].max())
# minimum plays (games, for defenders) in a season to count a player-season, and the unit
MIN = {"qb": 300, "rush": 100, "rec": 50, "def": 8, "fg": 15, "punt": 30}
UNIT = {"qb": "play", "rush": "run", "rec": "target", "def": "game", "fg": "attempt", "punt": "punt"}
N_SPLITS = 40
rng = np.random.default_rng(0)


def per_game(role: str) -> pd.DataFrame:
    """One row per player per game: WPA and EPA (points) and plays. Defenders get every game they had a defensive box
    line in, credited or not, so a game without a credited play counts as zero."""
    r = R[R["role"] == role]
    a = r.groupby(["athlete_id", "season", "event_id"]).agg(wpa=("wpa", "sum"), epa=("epa", "sum"), n=("wpa", "size"))
    a = a.reset_index()
    a["wpa"] *= 100
    if role == "def":
        g = G[G["defense"]][["athlete_id", "season", "event_id"]]
        a = g.merge(a, on=["athlete_id", "season", "event_id"], how="left").fillna({"wpa": 0.0, "epa": 0.0})
        a["n"] = 1
    return a


def rates(d: pd.DataFrame, by) -> pd.DataFrame:
    s = d.groupby(by).agg(wpa=("wpa", "sum"), epa=("epa", "sum"), n=("n", "sum"), g=("event_id", "nunique")).reset_index()
    s["wpa_pp"], s["epa_pp"] = s["wpa"] / s["n"], s["epa"] / s["n"]
    return s


def split_half(d: pd.DataFrame, lo: int) -> tuple[float, float, float, int]:
    """Average over random splits of each player-season's games into halves: the correlation of the two halves'
    rates, for WPA and for EPA, the average plays per half, and the number of player-seasons."""
    tot = d.groupby(["athlete_id", "season"])["n"].transform("sum")
    d = d[tot >= lo]
    rw, re_, nh = [], [], []
    for _ in range(N_SPLITS):
        h = d.assign(h=rng.integers(0, 2, len(d)))
        s = h.groupby(["athlete_id", "season", "h"]).agg(wpa=("wpa", "sum"), epa=("epa", "sum"), n=("n", "sum"))
        s = s.unstack("h").dropna()
        a = s[("wpa", 0)] / s[("n", 0)], s[("wpa", 1)] / s[("n", 1)]
        b = s[("epa", 0)] / s[("n", 0)], s[("epa", 1)] / s[("n", 1)]
        rw.append(np.corrcoef(*a)[0, 1])
        re_.append(np.corrcoef(*b)[0, 1])
        nh.append(float(s[[("n", 0), ("n", 1)]].to_numpy().mean()))
    return float(np.mean(rw)), float(np.mean(re_)), float(np.mean(nh)), int(len(s))


def half_signal(r: float, n: float) -> float:
    """Plays (games) for a rate to be half signal, from a split-half correlation r at n per half: r = n / (n + K)."""
    return n * (1 - r) / r if r > 0 else float("inf")


summary, leaders = [], {}
for role in MIN:
    d = per_game(role)
    rw, re_, nh, k = split_half(d, MIN[role])
    s = rates(d, ["athlete_id", "season"])
    q = s[s["n"] >= MIN[role]]
    nxt = q.assign(season=q["season"] - 1).set_index(["athlete_id", "season"])
    yy = q.set_index(["athlete_id", "season"]).join(nxt, rsuffix="_next", how="inner")
    lg = float(d["wpa"].sum() / d["n"].sum())
    K = half_signal(rw, nh)
    summary.append({"role": role, "unit": UNIT[role], "player_seasons": k, "per_half": round(nh),
                    "split_half_wpa": round(rw, 2), "split_half_epa": round(re_, 2),
                    "year_to_year_wpa": round(yy["wpa_pp"].corr(yy["wpa_pp_next"]), 2),
                    "year_to_year_epa": round(yy["epa_pp"].corr(yy["epa_pp_next"]), 2),
                    "wpa_vs_epa": round(q["wpa_pp"].corr(q["epa_pp"]), 2),
                    "half_signal_wpa": round(K), "half_signal_epa": round(half_signal(re_, nh)),
                    "league_per": round(lg, 3)})
    K = K if np.isfinite(K) else 1e6
    for lab, t in (("season", s[s["season"] == S]), ("career", rates(d, ["athlete_id"]))):
        t = t.assign(steadied=(t["wpa"] + K * lg) / (t["n"] + K), name=t["athlete_id"].map(names))
        t = t[t["n"] >= (MIN[role] if lab == "career" else MIN[role] // 2) * (5 if lab == "career" else 1)]
        leaders[(role, lab)] = t.sort_values("wpa", ascending=False)[
            ["name", "n", "g", "wpa", "wpa_pp", "steadied", "epa", "epa_pp"]].round(3)

out = pd.DataFrame(summary)
pd.set_option("display.width", 200)
print(out.to_string(index=False))
out.to_csv(OUT / "stability.csv", index=False)
for (role, lab), t in leaders.items():
    t.to_csv(OUT / f"{role}-{lab}.csv", index=False)
    print(f"\n{role} {lab}: top and bottom by total WPA (points)")
    print(pd.concat([t.head(5), t.tail(3)]).to_string(index=False))
