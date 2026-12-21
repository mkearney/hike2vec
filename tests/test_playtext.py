import gzip
import json

import numpy as np
import pandas as pd
import requests

from hike2vec import espn, playtext


def test_nfl_penalties():
    pens = playtext.penalties("(Shotgun) M.Rudolph pass incomplete short right. Penalty on PIT-M.Iheanachor, "
                              "Ineligible Downfield Pass, declined.")
    assert pens == [{"team": "PIT", "player": "M.Iheanachor", "type": "Ineligible Downfield Pass", "yds": None,
                     "status": "declined"}]
    two = playtext.penalties("C.Hubbard left guard to CAR 30 for 5 yards. Penalty on CAR-M.Jordan, Offensive Holding, "
                             "offsetting, enforced at CAR 25 - No Play. Penalty on TB-S.McLendon, Tripping, offsetting.")
    assert [(p["team"], p["status"]) for p in two] == [("CAR", "offsetting"), ("TB", "offsetting")]
    p = playtext.penalties("PENALTY on TB-C.Davis III, Face Mask (15 Yards), 15 yards, enforced at ATL 44.")[0]
    assert (p["player"], p["type"], p["yds"], p["status"]) == ("C.Davis III", "Face Mask (15 Yards)", 15, "accepted")
    p = playtext.penalties("PENALTY on NYJ, Delay of Game, 5 yards, enforced at NYJ 35 - No Play.")[0]
    assert (p["team"], p["player"], p["type"], p["yds"]) == ("NYJ", None, "Delay Of Game", 5)


def test_college_penalties():
    pp = playtext.penalties
    p = pp("Robert Welton rush for 2 yards to the Richm 46, tackled by Sherman Logan, Appalachian St penalty 15 yard "
           "illegal block on Matt Cline accepted.")[0]
    assert (p["team"], p["type"], p["yds"], p["player"], p["status"]) == \
        ("Appalachian St", "Illegal Block", 15, "Matt Cline", "accepted")
    assert pp("HARVARD penalty holding declined")[0]["status"] == "declined"
    p = pp("ALBANY Penalty, false start (Nic Ketter) to the Alban 38")[0]
    assert (p["team"], p["type"], p["player"], p["yds"]) == ("ALBANY", "False Start", "Nic Ketter", None)
    assert pp("NEW HAMPSHIRE Penalty, false start (-5 Yards) to the RIsld 23")[0]["yds"] == 5
    p = pp("Ben Scott pass incomplete to Jared Harrell, PENALTY EWU holding (Victor Gamboa) 10 yards to the UCD47, "
           "1ST DOWN UCD, NO PLAY.")[0]
    assert (p["team"], p["type"], p["player"], p["yds"]) == ("EWU", "Holding", "Victor Gamboa", 10)
    p = pp("PENALTY ILL Tripping on JERESATY, Blake enforced 15 yards from the IOW28 to the IOW43. NO PLAY")[0]
    assert (p["team"], p["type"], p["player"], p["yds"]) == ("ILL", "Tripping", "JERESATY, Blake", 15)
    p = pp("PENALTY FSU UNS: Unsportsmanlike Conduct declined")[0]
    assert (p["team"], p["type"], p["status"]) == ("FSU", "Unsportsmanlike Conduct", "declined")
    p = pp("PENALTY GT Offside (#7 D.Penson). NO PLAY")[0]
    assert (p["team"], p["type"], p["player"]) == ("GT", "Offside", "D.Penson")


def _plays(rows):
    base = dict(kind="pass", complete=False, no_play=False, penalty=False, turnover=False, down=1, off="H", yac=None,
                _pd=None, text="")
    p = pd.DataFrame([{**base, **r} for r in rows])
    p["def"] = np.where(p["off"] == "H", "A", "H")
    return p


TEAMS = {"H": {"abbr": "UGA", "location": "Georgia", "name": "Georgia Bulldogs"},
         "A": {"abbr": "GT", "location": "Georgia Tech", "name": "Georgia Tech Yellow Jackets"}}


def _details(rows):
    return playtext.add_details(_plays(rows), TEAMS, lambda team, name: f"{team}:{name}" if team and name else None)


def test_catch_and_throw_spots_give_air_yards():
    p = _details([
        # learns UGA = the home offense: a run from its own 25 for 5 ends "to the UGA30"
        dict(kind="rush", yl100=75, yds=5, text="X run for 5 yards to the UGA30"),
        dict(complete=True, yl100=70, yds=13, text="Shotgun #14 G.Stockton pass complete short left to #1 T.Taylor "
                                                   "caught at UGA35, for 13 yards to the UGA43 (#18 K.Jones)"),
        dict(yl100=57, yds=0, text="A pass incomplete short middle to #9 B thrown to UGA48"),
        dict(complete=True, yl100=40, yds=12, yac=7, text="A pass short left to B to GT 28 for 12 yards (C)."),
        dict(complete=True, yl100=40, yds=44, text="D.Brees pass deep middle to L.Moore for 44 yards, TOUCHDOWN. "
                                                   "Pass 34, YAC 10"),
    ])
    assert p["air_yds"].tolist()[1:] == [5.0, 5.0, 5.0, 34.0]
    assert p["yac"].tolist()[1] == 8.0 and p["yac"].tolist()[3] == 7.0 and np.isnan(p["yac"].tolist()[2])


def test_penalty_team_player_and_yards():
    p = _details([
        dict(kind="rush", yl100=75, yds=5, text="X run for 5 yards to the UGA30"),
        dict(kind="rush", off="A", yl100=60, yds=10, text="Y run for 10 yards to the UGA50"),
        # "UGA" is known from the spots; a penalty-only play gains exactly its yards
        dict(kind="penalty", yl100=70, yds=-5, penalty=True, no_play=True,
             text="Georgia Penalty, false start (Nic Ketter) to the UGA 25"),
        # "TSU" never shows up in a spot, but only the defense can be offside on defense
        dict(kind="penalty", yl100=70, yds=5, penalty=True, no_play=True,
             text="PENALTY TSU Offside Defense (#7 D.Penson) 5 yards from UGA30 to UGA35. NO PLAY"),
        dict(kind="rush", yl100=40, yds=3, penalty=True, text="Z run for 3 yards. PENALTY TSU Face Mask (#9 Q) 15 yards "
                                                               "from GT 37 to GT 22"),
    ])
    assert p["pen_n"].tolist() == [0, 0, 1, 1, 1]
    assert p["pen_team"].tolist()[2:] == ["H", "A", "A"]
    assert p["pen_yds"].tolist()[2:] == [5, 5, 15]
    assert p["pen_player_id"].tolist()[2] == "H:Nic Ketter"


def test_compact_keeps_wall_clock_yac_and_penalty():
    play = {"sequenceNumber": "1", "type": {"id": "24"}, "text": "pass", "period": {"number": 1},
            "clock": {"displayValue": "15:00"}, "wallclock": "2025-09-07T17:03:00Z", "yardsAfterCatch": 4,
            "penalty": {"yards": 6, "type": {"text": "Offensive Holding"}, "status": {"slug": "accepted"}}}
    js = {"header": {"id": "1", "competitions": [{}]}, "drives": {"previous": [{"team": {"id": "1"}, "plays": [play]}]}}
    c = espn._compact(js)
    assert c["cv"] == espn.COMPACT_VERSION
    assert {k: c["plays"][0][k] for k in ("wc", "yac", "pd")} == \
        {"wc": "2025-09-07T17:03:00Z", "yac": 4, "pd": {"type": "Offensive Holding", "yds": 6, "status": "accepted"}}


def test_upgrade_refetches_old_summaries_once(tmp_path, monkeypatch):
    monkeypatch.setattr(espn, "RAW", tmp_path)
    d = tmp_path / "summaries" / "2020"
    d.mkdir(parents=True)

    def save(eid, n):
        with gzip.open(d / f"{eid}.json.gz", "wt") as f:
            json.dump({"id": eid, "injuries": ["at kickoff"], "plays": [{"text": "old"}] * n}, f)
    save("1", 1)        # ESPN now has the game with a wall-clock time on each play
    save("2", 3)        # ESPN now has fewer plays: keep ours
    save("3", 1)        # ESPN no longer serves it
    fetched = []

    def fake_get_json(url):
        eid = url.rsplit("=", 1)[1]
        fetched.append(eid)
        if eid == "3":
            raise requests.HTTPError("404")
        return {"header": {"id": eid, "competitions": [{}]}, "drives": {"previous": [{"team": {"id": "1"}, "plays": [
            {"text": "new", "wallclock": "2020-09-13T17:00:00Z"}]}]}}
    monkeypatch.setattr(espn, "get_json", fake_get_json)
    assert espn.upgrade_summaries(2013, 10) == 0                 # before ESPN had wall-clock times
    assert espn.upgrade_summaries(2020, 10, workers=1) == 3
    read = {e: espn.read_gz(d / f"{e}.json.gz") for e in "123"}
    assert read["1"]["plays"][0]["wc"] == "2020-09-13T17:00:00Z"
    assert read["1"]["injuries"] == ["at kickoff"]             # only the plays are replaced
    assert read["2"]["plays"][0]["text"] == "old" and read["3"]["plays"][0]["text"] == "old"
    assert all(r["cv"] == espn.COMPACT_VERSION for r in read.values())
    assert espn.upgrade_summaries(2020, 10) == 0 and sorted(fetched) == ["1", "2", "3"]
