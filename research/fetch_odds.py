"""Fetch ESPN's per-game odds list (every provider, with open/close where kept) for backtest games into data/<league>/raw/espn/odds/."""
import json, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pandas as pd, requests

ROOT = Path(__file__).resolve().parents[1]
LG = sys.argv[1] if len(sys.argv) > 1 else "nfl"
SPORT = {"nfl": "nfl", "cfb": "college-football"}[LG]
bt = pd.read_pickle(ROOT / f"artifacts/{LG}/backtest.pkl")
if len(sys.argv) > 2:
    bt = bt[bt.season.isin([int(x) for x in sys.argv[2].split(",")])]
todo = bt[["season", "event_id"]].drop_duplicates()
S = requests.Session()

def get(row):
    s, e = row
    f = ROOT / f"data/{LG}/raw/espn/odds/{s}/{e}.json"
    if f.exists():
        return 0
    f.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://sports.core.api.espn.com/v2/sports/football/leagues/{SPORT}/events/{e}/competitions/{e}/odds?limit=100"
    for i in range(4):
        try:
            r = S.get(url, timeout=30)
            if r.status_code == 404:
                f.write_text("{}"); return 1
            r.raise_for_status()
            f.write_text(json.dumps(r.json())); return 1
        except Exception:
            time.sleep(2 ** i)
    return 0

with ThreadPoolExecutor(6) as ex:
    n = sum(ex.map(get, todo.itertuples(index=False, name=None)))
print(len(todo), "fetched", n)
