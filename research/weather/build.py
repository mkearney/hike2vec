"""Everything the study needs, for one league: ESPN summaries for every season (slow the first time), the
point-in-time modelling table, observed kickoff weather for every finished game (history/<league>/weather.parquet),
and each venue station's normals (history/<league>/weather_normals.parquet)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as exp  # noqa: E402
import time  # noqa: E402
import pickle  # noqa: E402
from concurrent.futures import ThreadPoolExecutor  # noqa: E402,F401

import numpy as np  # noqa: E402,F401
import pandas as pd  # noqa: E402

from hike2vec import epa, features, geo, parse, pipeline, qb, ratings, weather  # noqa: E402
from hike2vec.config import COLLEGE, FIRST_SEASON, LEAGUE, current_season  # noqa: E402


STATES = ("AL AK AZ AR CA CO CT DE DC FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH NJ NM NY NC ND OH "
          "OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY").split()


def stations():
    """Rebuild hike2vec/stations.csv.gz. US stations come from the archive's own ASOS lists (positions and elevations
    that match the reports it serves), keeping those reporting since before the 2008 season and still running. Stations
    abroad keep the rows already in the file, which came from Meteostat's station list."""
    from hike2vec.http import get
    rows = []
    for s in STATES:
        for x in get(f"https://mesonet.agron.iastate.edu/geojson/network/{s}_ASOS.geojson").json()["features"]:
            p = x["properties"]
            if (p.get("archive_begin") or "9999") > "2008-08-15" or (p.get("archive_end") or "9999") < "2025-01-01":
                continue
            lon, lat = x["geometry"]["coordinates"]
            rows.append({"icao": "K" + x["id"] if len(x["id"]) == 3 else x["id"], "lat": round(lat, 4), "lon": round(lon, 4),
                         "elev_m": p.get("elevation")})
    us = pd.DataFrame(rows).dropna().drop_duplicates("icao")
    old = pd.read_csv(weather.STATIONS)
    abroad = old[~old["icao"].str.match(r"^(K|PA|PH)") & ~old["icao"].isin(us["icao"])]
    out = pd.concat([us, abroad], ignore_index=True).sort_values("icao")
    out.to_csv(weather.STATIONS, index=False, compression="gzip")
    print(len(us), "US stations,", len(abroad), "abroad")


def table():
    """The modelling table the way pipeline.run builds it, finished games only, pickled to WX_OUT/T_<league>.pkl."""
    S_now = current_season()
    seasons = range(FIRST_SEASON, S_now + 1)
    ev = pipeline.refresh(seasons, offline=True)
    G, up = pipeline.load_games(ev, seasons)
    lines = pd.read_parquet(pipeline.LINES)
    lines["event_id"] = lines["event_id"].astype(str)
    G = G.drop(columns=["home_line", "total_line", "line_provider"]).merge(lines, on="event_id", how="left")
    prior = pipeline.level_prior(pipeline.MEMBERS) if COLLEGE else None
    if COLLEGE:
        geo.set_college_homes(pd.concat([G, up], ignore_index=True))
    P = parse.load("plays", seasons)
    P = epa.prepare(P, G)
    ep = epa.load_model()
    P = epa.add_epa(P, ep)
    tg = ratings.team_games(G, P)
    snaps, finals = ratings.snapshots(tg)
    elo_pre, elo_R = ratings.elo(G, prior)
    kal_pre, kal = ratings.kalman(G, prior=prior)
    qg = qb.qb_games(P, G, parse.load("players", seasons))
    qbp, book, hist = qb.pregame(qg, G, qb.draft_priors())
    allG = G.copy()
    allG["wk"] = ratings.week_index(allG)
    sides = features.side_frame(allG, snaps, finals, elo_pre, kal_pre, qbp)
    T = features.game_table(allG, sides)
    lgt = G.assign(t=G["home_pts"] + G["away_pts"]).groupby("season")["t"].mean()
    T["lg_total"] = T["season"].map(lambda s: lgt.get(s - 1, lgt.get(s, 44.0)))
    out = f"{exp.OUT}/T_{LEAGUE}.pkl"
    pickle.dump({"T": T, "G": G, "events": ev, "tg": tg, "qg": qg, "members": pipeline.MEMBERS}, open(out, "wb"))
    print(LEAGUE, len(T), "rows")


def station_weather():
    d = pickle.load(open(f"{exp.OUT}/T_{LEAGUE}.pkl", "rb"))
    if COLLEGE:
        geo.set_college_homes(d["G"])
    w = weather.build(d["G"], d["events"], workers=2)
    print(LEAGUE, len(w), "games with weather", w["source"].value_counts().to_dict(), flush=True)


def normals():
    """Normals for every venue's nearest station, from its cached reports (past seasons fetched first)."""
    d = pickle.load(open(f"{exp.OUT}/T_{LEAGUE}.pkl", "rb"))
    if COLLEGE:
        geo.set_college_homes(d["G"])
    v = weather.venue_info(d["G"], d["events"])
    st = {}
    for s, loc in zip(v["station"], v["loc"]):
        if isinstance(s, str) and loc is not None:
            st.setdefault(s, loc[1])
    seasons = range(FIRST_SEASON, current_season())
    for s in st:
        try:
            weather.backfill(s, seasons)
        except Exception as e:
            print("  ", s, e, flush=True)
    n = weather.build_normals(sorted(st.items()), seasons)
    n.to_parquet(weather.NORMALS, index=False)
    print(LEAGUE, len(n), "normals rows,", n["station"].nunique(), "stations")


if __name__ == "__main__":
    t0 = time.time()
    pipeline.refresh(range(FIRST_SEASON, current_season() + 1))
    table()
    station_weather()
    normals()
    print(round(time.time() - t0), "s")
