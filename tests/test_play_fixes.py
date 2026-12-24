"""Fixes to what the play-by-play says: where a play starts, its down and distance, and games with a short play list. The
live game page reads the same feed in the browser, so it makes the same fixes (docs/assets/js/live.js)."""
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from hike2vec import espn, parse

H, A = "1", "2"          # the home and away teams

# (down, distance, yards to the end zone, team, yard line from the home team's goal line)
ENDS = [[2, 7, 57, H, 57], [2, 7, 43, H, 57], [2, 7, 57, A, 43], [2, 7, 30, A, 43], [1, 0, 4, H, 96], [3, 0, 0, H, 88],
        [1, 10, 100, A, 35], [1, 10, 65, H, 35], [4, 3, None, A, 22], [1, 0, 60, H, 40], [None, None, 35, None, 35],
        [2, 5, 50, H, 0], [2, 5, 50, H, None], [4, 1, 71, A]]


def test_the_yard_line_settles_where_an_nfl_play_started(monkeypatch):
    monkeypatch.setattr(parse, "COLLEGE", False)
    assert parse.spot([2, 7, 57, H, 57], H, still=True) == 43       # an incompletion listed from the wrong end
    assert parse.spot([2, 7, 57, H, 57], H, still=False) == 57      # a run: its yard line is sometimes where it ended
    assert parse.spot([2, 7, 30, A, 43], H, still=True) == 43       # the away team's yards to go are the yard line
    assert parse.spot([2, 7, 57, H], H, still=True) == 57           # a summary saved before the yard line was kept
    assert parse.spot([2, 7, 57, H, 0], H, still=True) == 57        # a blank yard line


def test_college_only_uses_the_yard_line_for_a_blank_spot(monkeypatch):
    monkeypatch.setattr(parse, "COLLEGE", True)
    assert parse.spot([2, 7, 57, H, 57], H, still=True) == 57
    assert parse.spot([3, 4, 0, H, 88], H, still=False) == 12
    assert parse.spot([3, 4, 100, A, 35], H, still=False) == 35


def test_kickoffs_have_no_down_and_zero_to_go_means_goal_to_go():
    assert parse.situation([1, 10, 65, H, 35], 65, kickoff=True) == (None, None)
    assert parse.situation([1, 0, 4, H, 96], 4, kickoff=False) == (1, 4)
    assert parse.situation([1, 0, 60, H, 40], 60, kickoff=False) == (1, 0)      # too far out: an empty row
    assert parse.situation([3, 2, 40, H, 60], 40, kickoff=False) == (3, 2)


@pytest.mark.skipif(not shutil.which("node"), reason="needs node")
@pytest.mark.parametrize("college", [False, True])
def test_the_live_page_reads_a_play_the_same_way(monkeypatch, college):
    monkeypatch.setattr(parse, "COLLEGE", college)
    src = (Path(__file__).resolve().parents[1] / "docs/assets/js/live.js").read_text()
    m = re.search(r"\nconst T_STILL = .*?\nfunction situation\(.*?\n}\n", src, re.S)
    assert m, "T_STILL to situation not found in live.js"
    ends = [{"down": e[0], "distance": e[1], "yardsToEndzone": e[2], "team": {"id": e[3]} if e[3] else None,
             "yardLine": e[4] if len(e) > 4 else None} for e in ENDS]
    texts = [("3", "pass", "(Shotgun) J.Allen pass incomplete short left"), ("5", "rush", "J.Cook up the middle for 4 yards"),
             ("52", "special", "S.Martin punts 45 yards"), ("53", "special", "T.Bass kicks 65 yards"), ("24", "pass", "x"),
             ("8", "penalty", "Burkhardt,Reese kickoff 34 yards"), ("5", "rush", "(Field Goal formation) H.Punter up the middle")]
    js = (f"const isNum = (v) => v !== null && v !== undefined && !Number.isNaN(v), CFB = {json.dumps(college)};\n{m.group(0)}\n"
          f"const ends = {json.dumps(ends)}, texts = {json.dumps(texts)};"
          "console.log(JSON.stringify([texts.map(([t, k, x]) => [isStill(t, x.toLowerCase()), isKickoff(t, k, x)]),"
          "ends.map((e) => [true, false].map((still) => [true, false].map((k) => { const s = situation(e, '1', still, k);"
          "return [s.down ?? null, s.togo ?? null, s.yl ?? null, s.team]; })))]));")
    flags, got = json.loads(subprocess.run(["node", "-e", js], check=True, capture_output=True, text=True).stdout)
    assert flags == [[t in parse.STILL_T or bool(parse.RE_STILL.search(x.lower())),
                      t in parse.KICKOFF_T or (k not in ("pass", "rush") and bool(parse.RE_KICKOFF.search(x)))] for t, k, x in texts]
    assert flags == [[True, False], [False, False], [True, False], [False, True], [False, False], [False, True], [False, False]]

    def want(e, still, kick):
        yl = parse.spot(e, H, still)
        return [*parse.situation(e, yl, kick), yl, e[3]]
    assert got == [[[want(e, still, kick) for kick in (True, False)] for still in (True, False)] for e in ENDS]


def play(typ, text, q=1, clock="10:00"):
    return {"type": typ, "text": text, "q": q, "clk": clock}


def test_a_short_play_list_is_filled_from_the_fuller_one(monkeypatch):
    box = [{"stats": {"completionAttempts": "10-20", "rushingAttempts": "10"}}, {"stats": {"completionAttempts": "8/15", "rushingAttempts": "15"}}]
    game = {"id": "9", "box_teams": box, "plays": [play("5", f"run {i}") for i in range(30)]}
    assert espn.missing_plays(game) == 30
    full = [play("5", f"run {i}") for i in range(60)]
    monkeypatch.setattr(espn, "core_plays", lambda e: full)
    assert espn.fill_plays(dict(game))["plays"] is full
    monkeypatch.setattr(espn, "core_plays", lambda e: full[:20])       # shorter still: keep what the summary has
    assert espn.fill_plays(dict(game))["plays"] == game["plays"]
    monkeypatch.setattr(espn, "core_plays", lambda e: pytest.fail("a full list needs no second look"))
    espn.fill_plays({**game, "plays": full[:55]})


def test_repeated_plays_in_the_core_list_count_once(monkeypatch):
    item = lambda t, c: {"type": {"id": "5"}, "text": t, "period": {"number": 1}, "clock": {"displayValue": c},  # noqa: E731
                         "team": {"$ref": "http://x/teams/7?lang=en"}, "drive": {"$ref": "d1"},
                         "start": {"down": 1, "distance": 10, "yardsToEndzone": 75, "yardLine": 25, "team": {"$ref": "http://x/teams/7?lang=en"}}}
    pages = {1: [item("a", "15:00"), item("b", "14:20")], 2: [item("a", "15:00"), item("c", "13:40")]}
    monkeypatch.setattr(espn, "get_json", lambda url: {"pageCount": 2, "items": pages[int(url.rsplit("=", 1)[1])]})
    got = espn.core_plays("9")
    assert [p["text"] for p in got] == ["a", "b", "c"]
    assert got[0]["s"] == [1, 10, 75, "7", 25] and got[0]["dt"] == "7" and got[0]["d"] == 0


def test_spring_2021_games_come_after_the_fall():
    assert espn._spring({"date": "2020-11-21T18:00Z", "stype": 2, "week": 12})["week"] == 12
    first = espn._spring({"date": "2021-02-13T18:00Z", "stype": 5, "week": 2})
    title = espn._spring({"date": "2021-05-16T18:00Z", "stype": 4, "week": 1})
    assert (first["stype"], first["week"]) == (2, 21) and (title["stype"], title["week"]) == (2, 34)
