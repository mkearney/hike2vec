"""Build history/nfl/lineups.parquet and history/nfl/pressures.parquet for hike2vec/blocking.py. Run it once a
year, after the season, to add it.

python research/wpa/lineups.py DOWNLOADS [SEASON ...]

With no seasons, it does every season from 2013 through the last finished one. DOWNLOADS is a folder for about 25 MB
of play-by-play and lineups a season. Lineups cover 2016 through 2022. From 2023 on they come from FTN, under a license
that needs credit (CC BY-SA), so they're left out. Without a lineup, each lineman counts for his share of the snaps."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from hike2vec import blocking, parse, pipeline, roster, wpa      # noqa: E402
from hike2vec.config import current_season      # noqa: E402
from hike2vec.http import get      # noqa: E402

LINEUP_SEASONS = range(2016, 2023)


def fetch(folder: Path, tag: str, name: str) -> Path:
    f = folder / name
    if not f.exists():
        f.write_bytes(get(f"{roster.REL}/{tag}/{name}", timeout=300).content)
    return f


def season_rows(folder: Path, s: int, G: pd.DataFrame, snaps: pd.DataFrame, ids: dict, ol: set, events: dict) -> pd.DataFrame:
    b = pd.read_parquet(fetch(folder, "pbp", f"play_by_play_{s}.parquet"), columns=[
        "game_id", "play_id", "posteam", "home_team", "play_type", "qb_dropback", "epa", "passer_player_id", "two_point_attempt"])
    b = b[b["play_type"].isin(["pass", "run"]) & (b["two_point_attempt"] != 1)].assign(line="", share="", event_id=lambda d: d["game_id"].map(events))
    if s in LINEUP_SEASONS:
        a = pd.read_parquet(fetch(folder, "pbp_participation", f"pbp_participation_{s}.parquet"), columns=["nflverse_game_id", "play_id", "offense_players"])
        b = b.merge(a.rename(columns={"nflverse_game_id": "game_id"}), on=["game_id", "play_id"], how="left")
        lines = [sorted({ids[p] for p in str(x).split(";") if p in ol and p in ids}) for x in b["offense_players"]]
        b["line"] = [";".join(x) if len(x) >= 5 else "" for x in lines]
        b["share"] = [";".join("1" * len(x)) if len(x) >= 5 else "" for x in lines]
    g = G.drop_duplicates("event_id").set_index("event_id")
    b = b[b["event_id"].isin(g.index)]
    home, h, w = b["posteam"] == b["home_team"], b["event_id"].map(g["home_id"]).astype(str), b["event_id"].map(g["away_id"]).astype(str)
    b = b.assign(season=s, off=np.where(home, h, w), kind=np.where(b["qb_dropback"] == 1, "pass", "run"), e=b["epa"].clip(-blocking.CLIP, blocking.CLIP).fillna(0),
                 qb=b["passer_player_id"].where(b["qb_dropback"] == 1).map(ids), **{"def": np.where(home, w, h)})
    main = b.dropna(subset=["qb"]).groupby(["event_id", "off"])["qb"].agg(lambda v: v.mode().iloc[0]).rename("main")
    b = b.join(main, on=["event_id", "off"])
    b["qb"] = b["qb"].fillna(b["main"]).fillna("")
    out = b.groupby(["event_id", "season", "off", "def", "kind", "qb", "line", "share"]).agg(n=("e", "size"), e=("e", "sum")).reset_index()
    # no lineup for these plays: everybody by his share of the game's snaps
    o = snaps[(snaps["grp"] == "OL") & (snaps["off"] > 0)]
    L = o.assign(share=o["off"].clip(upper=1).round(3).astype(str)).groupby(["event_id", "team_id"]).agg(line2=("athlete_id", ";".join), share2=("share", ";".join))
    out = out.join(L, on=["event_id", "off"])
    none = out["line"] == ""
    out["line"], out["share"] = out["line"].mask(none, out.pop("line2")).fillna(""), out["share"].mask(none, out.pop("share2")).fillna("")
    print(s, f"{out['n'].sum():,} plays, {100 * (1 - out.loc[none, 'n'].sum() / out['n'].sum()):.0f} percent with a lineup", flush=True)
    return out.astype({"n": "int32", "e": "float32"})


def main(folder: str, seasons: list[int]):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    seasons = seasons or list(range(wpa.FIRST_SEASON, current_season()))
    G, _ = pipeline.load_games(pipeline.refresh(range(2008, current_season() + 1), offline=True), seasons)
    G["event_id"] = G["event_id"].astype(str)
    box = parse.load("players", seasons)
    p = pd.read_parquet(roster._file("players", "players.parquet", fresh=True), columns=["gsis_id", "espn_id", "position_group"]).dropna()
    ids = dict(zip(p["gsis_id"], pd.to_numeric(p["espn_id"]).astype("int64").astype(str)))
    ol = set(p.loc[p["position_group"] == "OL", "gsis_id"])
    sched = pd.read_csv(roster._file("schedules", "games.csv", fresh=True), usecols=["game_id", "espn"]).dropna()
    events = dict(zip(sched["game_id"], sched["espn"].astype("int64").astype(str)))
    R, B = [], []
    for s in seasons:
        snaps = wpa.box_ids(wpa.snap_counts(s, G), box[box["season"] == s])
        R.append(season_rows(folder, s, G, snaps, ids, ol, events))
        B.append(blocking.pressures(s, G, snaps, R[-1]))
    for new, f in ((pd.concat(R), blocking.LINEUPS), (pd.concat([b for b in B if len(b)]), blocking.PRESSURES)):
        old = pd.read_parquet(f) if f.exists() else new.iloc[:0]
        out = pd.concat([old[~old["season"].isin(seasons)], new], ignore_index=True)
        out.sort_values(["season", *[c for c in ("event_id", "off", "kind", "line", "athlete_id") if c in out]]).to_parquet(f, index=False)
        print(f.name, len(out), f"{f.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main(sys.argv[1], [int(s) for s in sys.argv[2:]])
