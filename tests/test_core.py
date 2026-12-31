"""Core checks: play parsing (NFL and college), scoring cleanup, EPA, quarterback values, the game models' symmetry,
NFL seeding, and the College Football Playoff simulation."""
import json
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from hike2vec import cfp, epa, parse, playoffs, qb
from hike2vec.model import Linear, lin_names, lin_X


def test_name_matching():
    R = parse.Roster()
    R.add("Amon-Ra St. Brown", "1")
    R.add("Jaxon Smith-Njigba", "2")
    R.add("Marvin Harrison Jr.", "3")
    R.add("Aaron Rodgers", "4")
    R.add("Aaron Jones", "5")
    assert R.find("A.St. Brown") == "1"
    assert R.find("J.Smith-Njigba") == "2"
    assert R.find("M.Harrison") == "3"
    assert R.find("Aa.Rodgers") == "4"
    assert R.find_full("Aaron Jones") == "5"
    # words that run on past the name
    assert [R.find(t) for t in ("A.St. Brown INTERCEPTED", "M.Harrison. Coverage", "A.Jones.Green Bay", "X.Nobody Here")] == ["1", "3", "5", None]


def test_actor_and_target_regex():
    body = parse.LEAD.sub("", "(15:00) (Shotgun) P.Mahomes pass short right to T.Kelce to KC 34 for 9 yards (F.Warner).")
    assert parse.RE_ACTOR.match(body).group(1) == "P.Mahomes"
    assert parse.RE_TARGET.search(body).group(1) == "T.Kelce"
    assert parse.RE_DEPTH.search(body).group(1) == "short"


def test_notes_before_the_play_are_skipped():
    f = lambda t: (m := parse.nfl_actor(t)) and (m.group(1), m.group(2))      # noqa: E731
    assert f("T.Kelce to KC 34 for 9 yards") == ("T.Kelce", "to")
    assert f("W.Gallman Jr. left tackle to NYG 13 for no gain (M.Golden).") == ("W.Gallman Jr", "left")
    assert f("#7 T.Hill at quarterback. (Shotgun) T.Hill right end to SF 42 for 10 yards.") == ("T.Hill", "right end")
    assert f("PIT 76-Adams eligible. L.Bell right tackle to PIT 24 for 5 yards.") == ("L.Bell", "right tackle")
    assert f("TWO-POINT CONVERSION ATTEMPT. A.Luck pass to D.Heyward-Bey is incomplete. ATTEMPT FAILS.") is None
    # a first name spelled out or left off, in a game that otherwise uses initials
    assert f("Alex Smith pass incomplete short right to K.Hunter.") == ("Alex Smith", "pass")
    assert f("Ryan sacked at ATL 25 for -10 yards (L.Woodley).") == ("Ryan", "sacked")
    assert f("Timeout #2 by SF at 01:52.") is None


def test_names_with_no_initial_find_their_player():
    R = parse.Roster()
    for name, aid in (("Matt Ryan", "1"), ("Alex Smith", "2"), ("Aldon Smith", "3"), ("Roddy White", "4")):
        R.add(name, aid)
    assert R.find_full("Alex Smith") == "2" and R.find_full("Ryan") == "1"
    assert R.find_full("Smith") is None and R.find_full("Jones") is None          # two teammates, and nobody
    p = _nfl_game(["Patrick Mahomes pass short left to T.Kelce for 9 yards.", "Mahomes sacked at KC 25 for -10 yards.",
                   "T.Gurley left tackle for 2 yards."], ["24", "7", "5"])
    assert p["passer_id"].tolist()[:2] == ["1", "1"] and p["target_id"][0] == "2" and p["rusher_id"][2] == "3"
    assert parse._cname("Palmer,Dennis") == parse._cname("Palmer, Dennis") == "Dennis Palmer"


def _nfl_game(texts, types):
    """One game parsed from play texts, all with the visitors ("A") on offense."""
    team = lambda i, ha: {"id": i, "homeAway": ha, "abbr": i, "score": "0", "linescores": []}      # noqa: E731
    names = [("A", "1", "Patrick Mahomes"), ("A", "2", "Travis Kelce"), ("A", "3", "Todd Gurley II"), ("A", "4", "Chad Henne"),
             ("H", "9", "T.J. Watt")]
    box = [{"team": t, "cat": "passing", "keys": [], "athletes": [{"id": i, "name": n, "stats": []}]} for t, i, n in names]
    plays = [{"type": k, "text": t, "q": 1, "clk": "10:00", "s": [1, 10, 50, "A"], "e": [1, 10, 50, "A"]} for t, k in zip(texts, types)]
    return parse.parse_game({"id": "g", "teams": [team("H", "home"), team("A", "away")], "box_players": box, "plays": plays}, {})[1]


def test_scoring_plays_name_their_players():
    """Scoring plays carry the scoring summary's text, which spells names out in a few forms that changed by season."""
    texts = {"Travis Kelce 19 Yd pass from Patrick Mahomes (Harrison Butker Kick)": "67",
             "Travis Kelce Pass From Patrick Mahomes for 1 Yd H.Butker extra point is GOOD, Center-J.Winchester.": "67",
             "Travis Kelce Pass From Patrick Mahomes for 2 Yrds TWO-POINT CONVERSION ATTEMPT. P.Mahomes pass to T.Kelce is "
             "complete. ATTEMPT SUCCEEDS. The Replay Official reviewed the runner broke the plane ruling, and the play was "
             "REVERSED. TWO-POINT CONVERSION ATTEMPT. P.Mahomes pass to T.Kelce is complete. ATTEMPT FAILS.": "67",
             "Todd Gurley II 7 Yard Rush G.Zuerlein extra point is GOOD, Center-J.McQuaide, Holder-J.Hekker.": "68",
             "Todd Gurley II 1 Yd Run (Harrison Butker Kick)": "68",
             "(1:12) (Shotgun) P.Mahomes pass short left to T.Kelce for 6 yards, TOUCHDOWN.": "67"}
    p = _nfl_game(list(texts), list(texts.values()))
    run = [t == "68" for t in texts.values()]
    assert [x if pd.notna(x) else None for x in p["passer_id"]] == [None if r else "1" for r in run]
    assert [x if pd.notna(x) else None for x in p["rusher_id"]] == ["3" if r else None for r in run]
    assert [x if pd.notna(x) else None for x in p["target_id"]] == [None if r else "2" for r in run]


def test_reversed_plays_and_direct_snaps_name_their_players():
    p = _nfl_game(["P.Mahomes pass short right to T.Kelce to KC 40 for 9 yards. The Replay Official reviewed the pass completion "
                   "ruling, and the play was REVERSED. (Shotgun) P.Mahomes pass incomplete short right to T.Kelce.",
                   " P.Mahomes pass incomplete deep left to T.Kelce.",
                   "(Shotgun) Direct snap to T.Gurley.  T.Gurley left tackle to KC 44 for 4 yards (T.Watt)."], ["3", "3", "5"])
    assert list(p["passer_id"][:2]) == ["1", "1"] and list(p["target_id"][:2]) == ["2", "2"] and p["rusher_id"][2] == "3"


def test_games_that_spell_every_name_out():
    full = ["Patrick Mahomes pass complete to Travis Kelce for 12 yds to the KC 45", "Todd Gurley run for 3 yds to the KC 48"]
    p = _nfl_game(full, ["24", "5"])
    assert (p["passer_id"][0], p["target_id"][0], p["rusher_id"][1]) == ("1", "2", "3")
    # a game that tells every play both ways keeps the names from the short version, so no play counts twice
    p = _nfl_game(["(9:12) P.Mahomes pass short left to T.Kelce to KC 45 for 12 yards (T.Watt)."] + full, ["24", "24", "5"])
    assert list(p["passer_id"].notna()) == [True, False, False] and p["rusher_id"].isna().all()


def test_an_interception_names_the_receiver():
    p = _nfl_game(["(Shotgun) P.Mahomes pass short left intended for T.Kelce INTERCEPTED by T.Watt at PIT 21. T.Watt to PIT 35 for "
                   "14 yards (P.Mahomes)."], ["26"])
    assert (p["passer_id"][0], p["target_id"][0]) == ("1", "2")


def test_nicknames_are_matched_through_the_box_score():
    plays = pd.DataFrame({"off": "A", "kind": "pass", "no_play": False, "rusher": None, "rusher_id": None,
                          "target": ["M.Brown", "R.Anderson", "R.Anderson", "T.Kelce", "D.Smith"], "target_id": [None, None, None, "2", None]})
    box = pd.DataFrame([("A", "2", "Travis Kelce", 1), ("A", "5", "Hollywood Brown", 1), ("A", "6", "Robbie Chosen", 2),
                        ("A", "7", "Rashee Rice", 0), ("A", "8", "Dalton Kincaid", 7)], columns=["team_id", "athlete_id", "name", "targets"])
    got = parse.fix_nicknames(plays, box)["target_id"]
    # the same last name, then the same initial and as many targets; seven targets don't fit a name seen once
    assert [x if pd.notna(x) else None for x in got] == ["5", "6", "6", "2", None]


def test_college_names_find_the_player_the_box_score_has(monkeypatch):
    monkeypatch.setattr(parse, "COLLEGE", True)
    R = parse.Roster()
    for aid, name in enumerate(("C.J. Stroud", "John Alan Richter", "Jalen Moreno-Cropper", "Kai Colon", "Thomas Von Grote", "Rashad Williams",
                                "Ryan Coleman-Williams", "Bert Emanuel Jr.", "T.J. Yates")):
        R.add(name, str(aid))
    look = lambda t: (R.find if parse.C_INITIAL.match(t) else R.find_full)(t)      # noqa: E731
    text = ("C.J. Stroud", "J.Richter", "Jalen Cropper", "K.Colón", "T.von Grote", "R.Williams", "Ryan Williams", "Jr. Bert Emanuel", "T.J. Yates middle", "C.J.Stroud")
    assert [look(parse._cname(t)) for t in text] == ["0", "1", "2", "3", "4", "5", "6", "7", "8", "0"]
    assert parse._cname("N/A") is None and look("John Adams") is None


def test_college_nicknames_are_matched_on_passes_runs_and_catches(monkeypatch):
    monkeypatch.setattr(parse, "COLLEGE", True)
    n = 6
    plays = pd.DataFrame({"off": "A", "kind": ["pass"] * n + ["rush"] * 2, "no_play": False, "sack": [False] * (n - 1) + [True, False, False],
                          "complete": [True] * 3 + [False] * 5, "passer": ["Sneed Dalton"] * n + [None] * 2, "passer_id": None,
                          "rusher": [None] * n + ["Zonovan Knight"] * 2, "rusher_id": None,
                          "target": ["Isaiah Jones"] * 4 + [None] * 4, "target_id": None})
    box = pd.DataFrame([("1", "Dalton Sneed", 5, None, None), ("2", "Bam Knight", None, 2, None), ("3", "Zay Jones", None, None, 3), ("4", " Team", None, 2, None)],
                       columns=["athlete_id", "name", "pass_att", "rush_att", "rec"]).assign(team_id="A")
    got = parse.fix_nicknames(plays, box)
    assert got["passer_id"][:n].eq("1").all() and got["rusher_id"][n:].eq("2").all() and got["target_id"][:4].eq("3").all()
    # a name settled in one game holds in the next, where the box score left him out
    more = parse.settle_names(pd.concat([got, plays.assign(passer_id=None).head(1), plays.assign(off="B", passer_id=None).head(1)], ignore_index=True))
    assert more["passer_id"].iloc[-2] == "1" and pd.isna(more["passer_id"].iloc[-1])


def test_a_pick_six_is_charged_to_the_passer():
    six = "T.J. Watt 46 Yrd Interception Return C.Boswell extra point is GOOD, Center-C.Kuntz, Holder-C.Waitman."
    p = _nfl_game([six, "C.Henne pass incomplete short left to T.Kelce.", "P.Mahomes sacked at KC 20 for -5 yards (T.Watt).", six],
                  ["36", "3", "7", "36"])
    assert list(p["passer_id"]) == ["4", "4", "1", "1"]        # the next passer when nobody has dropped back yet
    assert list(p["interception"]) == [True, False, False, True]


def _game(rows):
    p = pd.DataFrame(rows)
    p["event_id"] = "g1"
    p["i"] = range(len(p))
    for c, v in (("text", ""), ("type", "5"), ("kind", "rush"), ("down", 1), ("togo", 10), ("yl100", 50)):
        if c not in p:
            p[c] = v
    games = pd.DataFrame({"event_id": ["g1"], "home_id": ["H"], "away_id": ["A"]})
    return epa.prepare(p, games)


def test_score_blips_are_cleaned_and_touchdowns_count_seven():
    # a field goal flashes up for one play, then disappears; later a touchdown is scored with the try separate
    rows = [dict(q=1, clock=800, off="H", hs=0, as_=0), dict(q=1, clock=760, off="H", hs=3, as_=0),
            dict(q=1, clock=720, off="H", hs=0, as_=0), dict(q=1, clock=700, off="H", hs=6, as_=0, text="X pass to Y, TOUCHDOWN."),
            dict(q=1, clock=700, off="H", hs=7, as_=0, type="61", kind="special", text="Z extra point is GOOD")]
    for r in rows:
        r["as"] = r.pop("as_")
    p = _game(rows)
    assert list(p["pts_off"]) == [0, 0, 0, 7, 0]
    assert list(p["next_score"][:4]) == [7, 7, 7, 7]


def test_repeated_plays_are_dropped():
    # some college feeds list a drive again, with the clock back where the drive began
    a = dict(q=1, clock=800, off="H", hs=0, down=1, togo=10, yl100=60, text="A.Back rush for 4 yards.")
    b = dict(q=1, clock=770, off="H", hs=0, down=2, togo=6, yl100=56, text="A.Back rush for 4 yards.")
    c = dict(q=1, clock=740, off="H", hs=0, down=3, togo=2, yl100=52, text="A.Back rush for 4 yards.")
    out = dict(q=1, clock=740, off="H", hs=0, down=0, togo=0, yl100=0, kind="other", text="Timeout")
    rows = [{**r, "as": 0} for r in (a, b, a, b, out, out, c)]
    p = _game(rows)
    assert p["i"].tolist() == [0, 1, 4, 5, 6]         # the second copy goes; two timeouts at one spot are real
    blank = [{**r, "as": 0, "text": ""} for r in (a, a)]
    assert len(_game(blank)) == 2                     # without text there's no telling


def test_late_zero_zero_timeout_row_does_not_erase_earlier_scores():
    # 2026 feeds: a timeout row late in the game shows 0-0, which used to wipe out the touchdown before it
    rows = [dict(q=1, clock=800, off="H", hs=0, as_=0), dict(q=1, clock=700, off="H", hs=7, as_=0, text="X pass to Y, TOUCHDOWN."),
            dict(q=1, clock=700, off="A", hs=7, as_=0), dict(q=2, clock=120, off="A", hs=0, as_=0, kind="other", text="Two-Minute Warning"),
            dict(q=2, clock=110, off="A", hs=7, as_=0)]
    for r in rows:
        r["as"] = r.pop("as_")
    p = _game(rows)
    assert list(p["pts_off"]) == [0, 7, 0, 0, 0]


def test_points_move_to_the_scoring_play():
    # older feeds: the running score changes on the play before the touchdown
    rows = [dict(q=1, clock=800, off="H", hs=0, as_=0, scoring=False), dict(q=1, clock=760, off="H", hs=6, as_=0, scoring=False),
            dict(q=1, clock=740, off="H", hs=6, as_=0, scoring=True, text="X rush for a 1 yard Touchdown."),
            dict(q=1, clock=740, off="H", hs=7, as_=0, type="61", kind="special", scoring=True, text="Extra Point")]
    for r in rows:
        r["as"] = r.pop("as_")
    p = _game(rows)
    assert list(p["pts_off"]) == [0, 0, 7, 0]


# The feed's running score going wrong, as (type, offense, scoring play, home, away, text) for each row.
MESSY = {
    # a touchdown posted two plays early, on both sides of a low reading
    "early": [("5", "H", 0, 0, 0, ""), ("5", "H", 0, 7, 0, ""), ("5", "H", 0, 0, 0, ""), ("67", "H", 1, 6, 0, "Pass for 8 yards, TOUCHDOWN."),
              ("61", "H", 1, 7, 0, "Extra point is GOOD"), ("5", "A", 0, 7, 0, ""), ("5", "A", 0, 7, 0, "")],
    # the score falls back for most of a drive, and a kickoff after the touchdown still has the old one
    "low": [("67", "A", 1, 0, 7, "Pass for 9 yards, TOUCHDOWN."), ("5", "H", 0, 0, 7, ""), ("5", "H", 0, 0, 0, ""), ("5", "H", 0, 0, 0, ""),
            ("68", "H", 1, 7, 7, "Run for 1 yard, TOUCHDOWN."), ("53", "H", 0, 0, 7, "Kickoff"), ("5", "A", 0, 7, 7, ""), ("5", "A", 0, 7, 7, "")],
    # a field goal and the next touchdown both posted at once: three points to the field goal and seven to the touchdown,
    # which is the offense's, so the other team's touchdown between them doesn't get them
    "both": [("5", "H", 0, 3, 0, ""), ("59", "H", 1, 3, 0, "38 Yd Field Goal"), ("5", "A", 0, 10, 0, ""), ("67", "A", 1, 10, 7, "5 Yd pass"),
             ("5", "H", 0, 10, 7, ""), ("68", "H", 1, 10, 7, "4 Yd Run"), ("5", "A", 0, 10, 7, "")],
    # a touchdown whose text tells the failed try is still a touchdown
    "try": [("68", "H", 1, 6, 0, "Tyler Huntley 1 Yd Run (Two-Point Pass Conversion Failed)"), ("5", "A", 0, 6, 0, ""), ("20", "H", 1, 6, 2, "SAFETY")],
    # three points for a field goal that a penalty wiped out, then four more for the touchdown
    "nullified": [("8", "H", 0, 3, 0, "20 yard field goal is GOOD, NULLIFIED by Penalty"), ("68", "H", 1, 7, 0, "1 Yd Run"), ("5", "A", 0, 7, 0, "")],
    # a pass intercepted in the end zone on the last play, posted as a safety until the game's last row
    "end": [("67", "A", 1, 0, 7, "9 Yd pass"), ("5", "H", 0, 0, 7, ""), ("26", "A", 0, 0, 9, "INTERCEPTED, Touchback."), ("66", "A", 0, 0, 7, "END GAME")],
}
CLEAN = {"early": [(0, 0), (0, 0), (0, 0), (6, 0), (7, 0), (7, 0), (7, 0)], "low": [(0, 7)] * 4 + [(7, 7)] * 4,
         "both": [(0, 0), (3, 0), (3, 0), (3, 7), (3, 7), (10, 7), (10, 7)], "try": [(6, 0), (6, 0), (6, 2)], "nullified": [(0, 0), (7, 0), (7, 0)], "end": [(0, 7)] * 4}


def _messy_rows(case):
    kind = {"61": "special", "53": "special", "59": "special", "66": "other", "20": "other"}
    return [{"type": t, "kind": kind.get(t, "rush"), "off": off, "scoring": bool(sc), "hs": h, "as": a, "text": x} for t, off, sc, h, a, x in MESSY[case]]


@pytest.mark.parametrize("case", MESSY)
def test_scores_never_go_down_and_land_on_the_scoring_play(case):
    p = _game([dict(r, q=1, clock=800) for r in _messy_rows(case)])
    assert list(zip(p["hs_c"], p["as_c"])) == CLEAN[case]
    if case == "both":
        assert list(p["pts_off"]) == [0, 3, 0, 7, 0, 7, 0]


def test_a_score_listed_too_early_goes_back_in_order():
    # a drive split in two: the touchdown is listed ahead of the plays that led to it, which have more time on the clock
    def row(clk, a, score=False, q=4):
        return {"q": q, "clk": clk, "hs": 20, "as": a, "score": score}
    game = [row("3:15", 10), row("1:37", 17, True), row("3:05", 10), row("2:41", 10), row("2:00", 10), row("1:37", 17), row("1:30", 17)]
    assert [p["clk"] for p in parse.fix_order(game)] == ["3:15", "3:05", "2:41", "2:00", "1:37", "1:37", "1:30"]
    assert parse.fix_order(game)[4]["score"]
    # a low reading right after a touchdown doesn't move it: those plays came later
    after = [row("3:15", 10), row("3:05", 17, True), row("3:05", 10), row("2:41", 10), row("2:00", 17)]
    assert parse.fix_order(after) == after


def test_epa_flips_on_change_of_possession():
    class Flat:  # EP = 1 everywhere
        def predict(self, X):
            return np.ones(len(X))
    rows = [dict(q=1, clock=800, off="H", down=1, togo=10, yl100=75, hs=0, **{"as": 0}),
            dict(q=1, clock=780, off="A", down=1, togo=10, yl100=60, hs=0, **{"as": 0})]
    p = epa.add_epa(_game(rows), Flat())
    assert p["epa"].iloc[0] == -2.0       # from +1 for us to +1 for them


def test_qb_shrinkage_and_decay():
    b = qb.QBBook()
    assert b.value("nobody", 2026)[0] == qb.PRIOR
    b.add("x", 2025, 500, 50.0)          # +0.10 per dropback last season
    v, n = b.value("x", 2026)
    assert n == 500 * qb.DECAY
    assert qb.PRIOR < v < 0.10


def test_qb_value_blends_epa_and_qbr():
    b = qb.QBBook(scale=75.0)
    b.add("x", 2026, 500, 50.0, 500, 500 * 75.0 * 0.20)     # +0.10 EPA per play, QBR worth +0.20
    v, n = b.value("x", 2026)
    K, p = qb.K_SHRINK, qb.PRIOR
    epa_v, qbr_v = (50.0 + K * p) / (500 + K), (500 * 0.20 + K * p) / (500 + K)
    assert n == 500 and np.isclose(v, (1 - qb.W_QBR) * epa_v + qb.W_QBR * qbr_v)


def test_new_quarterbacks_count_as_unproven():
    assert qb.unproven(0) == 1 and np.isclose(qb.unproven(qb.UNPROVEN), 0.5)
    g = pd.DataFrame([(str(w), 2026, f"2026-09-{7 * w:02d}T17:00Z", "H", "V", 21.0, 20.0) for w in (1, 2, 3)],
                     columns=["event_id", "season", "date", "home_id", "away_id", "home_pts", "away_pts"])
    who = {"1": "S", "2": "S", "3": "N"}                # H plays S twice, then someone new. V plays the same one throughout
    qg = pd.DataFrame([dict(season=2026, event_id=e, off=t, passer_id=p, db=60, runs=0, epa_rel=0.0, run_rel=0.0, qbr_n=0.0, qbr_rel=0.0, first_i=i)
                       for e in who for i, (t, p) in enumerate((("H", who[e]), ("V", "R")))])
    pre, book, hist = qb.pregame(qg, g)
    new = pre.set_index(["team", "event_id"])["qb_new"]
    half = qb.unproven(60)
    assert new["H"].tolist() == [1.0, half, 1.0] and new["V"].tolist() == [1.0, half, qb.unproven(120)]
    _, usual = qb.baseline_now(book, hist, "H", 2026)   # S, S, and N: the team's recent starters, on average
    w = qb.BASE_DECAY ** np.array([2, 1, 0])
    assert np.isclose(usual, (w * [qb.unproven(120), qb.unproven(120), half]).sum() / w.sum())
    assert qb.baseline_now(book, hist, "nobody", 2026) == (qb.PRIOR, 1.0)


def test_qb_games_counts_designed_runs_and_box_score_qbr():
    base = dict(season=2026, event_id="1", off="H", kneel=False, spike=False, no_play=False, scramble=False,
                passer=None, rusher=None, passer_id=None, rusher_id=None)
    plays = [dict(base, kind="pass", epa=0.5, passer_id="Q", passer="J.Allen") for _ in range(12)]
    plays += [dict(base, kind="rush", epa=1.0, rusher_id="Q", rusher="J.Allen"),          # designed run: counts
              dict(base, kind="rush", epa=-1.0, rusher_id="R", rusher="J.Cook"),          # a running back: doesn't
              dict(base, kind="pass", epa=-0.5, passer_id="R", passer="J.Cook")]          # a one-off trick pass
    games = pd.DataFrame({"event_id": ["1"], "season": [2026], "date": ["2026-09-07T17:00Z"]})
    box = pd.DataFrame({"event_id": ["1"], "athlete_id": ["Q"], "season": [2026], "qbr": [70.0], "pass_att": [12.0],
                        "sacked": [0.0], "rush_att": [1.0]})
    q = qb.qb_games(pd.DataFrame(plays), games, box).set_index("passer_id")
    assert q.loc["Q", "db"] == 12 and q.loc["Q", "runs"] == 1 and q.loc["R", "runs"] == 0
    assert np.isclose(q.loc["Q", "run_rel"], 1.0)                 # vs the league's average run (0.0 here)
    assert q.loc["Q", "qbr_n"] == 13 and np.isclose(q.loc["Q", "qbr_rel"], 0.0)   # the only QBR is the average


def test_quarterbacks_are_measured_against_the_league_so_far():
    games = pd.DataFrame({"event_id": ["a", "b", "c", "d"], "season": [2024, 2025, 2025, 2025],
                          "date": ["2024-09-08T17:00Z", "2025-09-07T17:00Z", "2025-09-08T00:20Z", "2025-09-14T17:00Z"]})
    v, n = pd.Series({"a": 100.0, "b": 0.0, "c": 200.0, "d": 900.0}), pd.Series({"a": 1000.0, "b": 1000.0, "c": 1000.0, "d": 1000.0})
    avg = qb.league_average(v, n, games)
    k = qb.LEAGUE_N
    assert np.isclose(avg["a"], 0.1)                                              # the first season has only itself
    assert np.isclose(avg["b"], (0.1 * k + 200) / (k + 2000)) and avg["b"] == avg["c"]    # one day's games share an average
    assert np.isclose(avg["d"], (0.1 * k + 1100) / (k + 3000))


def test_starter_is_the_first_dropback_not_the_most():
    # the starter throws 3 passes and is hurt; the backup throws 20; a receiver's trick pass opens the next game
    qg = pd.DataFrame({"event_id": ["1", "1", "2", "2"], "off": ["H"] * 4, "passer_id": ["S", "B", "W", "B"],
                       "db": [3, 20, 1, 30], "first_i": [2, 40, 1, 5]})
    qg = pd.concat([qg, pd.DataFrame({"event_id": ["0"], "off": ["H"], "passer_id": ["S"], "db": [30], "first_i": [1]})])
    first = qb.starters(qg).set_index("event_id")["passer_id"]
    most = qb.starters(qg, "most").set_index("event_id")["passer_id"]
    assert first["1"] == "S" and most["1"] == "B"      # known at kickoff vs known afterward
    assert first["2"] == "B"                            # one career pass isn't a quarterback


def test_trick_passers_arent_quarterbacks():
    """A center charged with a dozen botched snaps over a career was once taken for the starting quarterback."""
    d = pd.DataFrame([("Q", str(g)) for g in range(2) for _ in range(6)] + [("C", str(g)) for g in range(12)],
                     columns=["passer_id", "event_id"])
    assert qb.quarterbacks(d) == {"Q"}
    assert qb.quarterbacks(d.groupby(["passer_id", "event_id"]).size().rename("db").reset_index()) == {"Q"}


def test_linear_model_is_antisymmetric():
    rng = np.random.default_rng(0)
    n = 300
    cols = {}
    for side in "ab":
        for c in ["pts_o", "pts_d", "epa_o", "epa_d", "p_pts_o", "p_pts_d", "p_epa_o", "p_epa_d", "elo", "kal", "play",
                  "qb_val", "qb_delta", "rest", "travel"]:
            cols[f"{side}_{c}"] = rng.normal(size=n)
        cols[f"{side}_gp"] = rng.integers(0, 17, n).astype(float)
    t = pd.DataFrame(cols)
    t["home"] = 0.0
    t["playoff"] = 0.0
    t["margin"] = 3 * (t["a_play"] - t["b_play"]) + rng.normal(size=n)
    m = Linear().fit(t)
    assert m.coef[m.names().index("d_play")] > 2.5
    swap = t.rename(columns={c: ("b" + c[1:] if c.startswith("a_") else "a" + c[1:]) for c in t.columns if c[:2] in ("a_", "b_")})
    assert np.allclose(m.predict(t), -m.predict(swap))
    college = lin_X(t, ("p_epa", "g*p_epa"))
    assert lin_X(t).shape[1] == len(lin_names()) == 9 and lin_names(("p_epa", "g*p_epa"))[:2] == ["d_p_epa_net", "g*d_p_epa_net"]
    net = (t["a_p_epa_o"] - t["a_p_epa_d"]) - (t["b_p_epa_o"] - t["b_p_epa_d"])
    assert np.allclose(college[:, 0], net) and np.allclose(college[:, 1], net * ((t["a_gp"] + t["b_gp"]) / 24).clip(0, 1))


def test_seeding_and_head_to_head():
    R = playoffs.Record()
    I = playoffs.IDX
    # Bills and Dolphins tie at 1-1 in the AFC East; the Bills won the head-to-head game
    R.add(I["2"], I["15"], 1.0)          # Bills beat Dolphins
    R.add(I["15"], I["17"], 1.0)         # Dolphins beat Patriots
    R.add(I["20"], I["2"], 1.0)          # Jets beat Bills
    order = playoffs.rank([I[t] for t in playoffs.DIVISIONS["AFC East"]], R, np.random.default_rng(0), True)
    assert order.index(I["2"]) < order.index(I["15"])
    seeds = playoffs.seed(R, np.random.default_rng(0), 7)
    assert len(seeds["AFC"]) == 7 and len(seeds["NFC"]) == 7
    assert len(set(seeds["AFC"]) | set(seeds["NFC"])) == 14


def test_settled_seeds_from_the_last_week():
    """2024 before week 18: Kansas City had the AFC 1 seed and Philadelphia the NFC 2 seed locked; Pittsburgh could
    still move. A remaining game outside the last week means no flags yet."""
    from pathlib import Path
    bt = pd.read_pickle(Path(__file__).resolve().parents[1] / "artifacts/nfl/backtest.pkl")
    g = bt[(bt["season"] == 2024) & (bt["stype"] == 2)].rename(columns={"a_team": "home_id", "b_team": "away_id"})
    g = g.assign(home_id=g["home_id"].astype(str), away_id=g["away_id"].astype(str), week=g["wk"])
    done, rem = g[g["wk"] < 18], g[g["wk"] == 18]
    flags = playoffs.rest_flags(done, rem, 2024, 18)
    assert flags["12"] == 1 and flags["21"] == 2 and "23" not in flags
    assert all(s > 0 for s in flags.values())
    assert playoffs.settled(done, rem, 2024)["29"] == 0          # Carolina was already out
    assert playoffs.rest_flags(g[g["wk"] < 17], g[g["wk"] >= 17], 2024, 18) == {}


def test_live_activity_and_new_finals(monkeypatch):
    import datetime as dt
    from hike2vec import live
    now = dt.datetime(2026, 11, 29, 18, 0, tzinfo=dt.timezone.utc)
    ev = [{"id": "1", "state": "post", "completed": True, "kickoff": now - dt.timedelta(hours=4), "name": "A@B"},
          {"id": "2", "state": "pre", "completed": False, "kickoff": now + dt.timedelta(minutes=90), "name": "C@D"}]
    assert not live.is_active(ev, 60, now)
    assert live.is_active(ev, 120, now)
    assert live.is_active([{**ev[1], "state": "in"}], 0, now)
    monkeypatch.setattr(live, "finals_on_site", lambda lg="nfl": {"1"})
    assert live.new_finals(ev) == []
    monkeypatch.setattr(live, "finals_on_site", lambda lg="nfl": set())
    assert [e["id"] for e in live.new_finals(ev)] == ["1"]
    # a college final the site already has doesn't count, whichever league the NFL list holds
    monkeypatch.setattr(live, "finals_on_site", lambda lg="nfl": {"9"} if lg == "cfb" else set())
    assert live.new_finals([{**ev[0], "id": "9", "league": "cfb"}]) == []


def test_pregame_refresh_is_due_once_before_kickoff():
    import datetime as dt
    from hike2vec import live
    now = dt.datetime(2026, 11, 29, 17, 0, tzinfo=dt.timezone.utc)
    k = now + dt.timedelta(minutes=60)
    e = {"id": "1", "state": "pre", "completed": False, "kickoff": k, "name": "A@B", "league": "nfl"}
    old, fresh = k - dt.timedelta(hours=20), k - dt.timedelta(minutes=50)
    assert live.pregame_due([e], now, {"nfl": {"1": old}}) == [e]              # the forecast is from last night
    assert live.pregame_due([e], now, {"nfl": {"1": None}}) == [e]             # no stored forecast yet
    assert live.pregame_due([e], now, {"nfl": {"1": fresh}}) == []             # already refreshed
    assert live.pregame_due([e], now, {"nfl": {}}) == []                       # not a game the site forecasts
    assert live.pregame_due([{**e, "kickoff": now + dt.timedelta(minutes=10)}], now, {"nfl": {"1": old}}) == []  # too late
    assert live.pregame_due([{**e, "kickoff": now + dt.timedelta(hours=3)}], now, {"nfl": {"1": old}}) == []     # too early
    assert live.pregame_due([{**e, "state": "in"}], now, {"nfl": {"1": old}}) == []

def test_college_play_text():
    ca = parse.college_actors
    assert ca("Rocco Becht pass complete to Dominic Overby for 6 yds to the KSU 49", "pass") == ("Rocco Becht", None, "Dominic Overby")
    assert ca("R. Becht pass to D. Overby for 23 yds for a TD (K. Konrardy KICK)", "pass") == ("R. Becht", None, "D. Overby")
    assert ca("Michael Trigg 4 Yd pass from Sawyer Robertson (Connor Hawkins Kick)", "pass") == ("Sawyer Robertson", None, "Michael Trigg")
    assert ca("Shotgun #4 Z.Eckhaus pass complete short left to #18 J.Meredith caught at LAT35, for 12 yards", "pass") == ("Z.Eckhaus", None, "J.Meredith")
    assert ca("Becht, Rocco pass incomplete to Eli Green", "pass")[0] == "Rocco Becht"
    assert ca("Abu Sama III run for a loss of 6 yards", "rush") == (None, "Abu Sama III", None)
    assert ca("Rocco Becht sacked by Jordan Allen for a loss of 4 yards", "pass")[0] == "Rocco Becht"


def test_cfp_title_game_note_and_bracket():
    confs = ["Big 12", "Big Ten", "SEC", "Conference USA", "American"]
    assert cfp.ccg_conf("Edward Jones Big 12 Championship", confs) == "Big 12"
    assert cfp.ccg_conf("Big Ten Championship", confs) == "Big Ten"
    assert cfp.ccg_conf("FCS Championship - First Round", confs) is None
    # 16 FBS teams in two conferences, team 0 by far the best; no games left, so the field is set by the score
    teams = [str(i) for i in range(16)]
    conf = {t: ("SEC" if int(t) < 8 else "Big Ten") for t in teams}
    power = {t: 20.0 - 2 * int(t) for t in teams}
    done = pd.DataFrame(columns=["home_id", "away_id", "neutral", "margin"])
    rem = pd.DataFrame(columns=["home_id", "away_id", "neutral"])
    ccgs = {"SEC": {"winner": "0", "teams": ["0", "1"]}, "Big Ten": {"winner": "8", "teams": ["8", "9"]}}
    fn = lambda h, a, n, p: power[h] - power[a] + (0 if n else 2.5)  # noqa: E731
    sim = cfp.simulate(teams, teams, conf, done, rem, ccgs, fn, 16.0, {t: 2.0 for t in teams}, power, 6.0, n_sims=400)
    by = {t["id"]: t for t in sim["teams"]}
    assert by["0"]["p_conf"] == 1 and by["0"]["p_cfp"] == 1 and by["8"]["p_cfp"] == 1   # champions are in
    assert abs(sum(t["p_cfp"] for t in sim["teams"]) - 12) < 1e-9
    assert abs(sum(t["p_champ"] for t in sim["teams"]) - 1) < 1e-9
    assert by["0"]["p_champ"] > by["11"]["p_champ"]
    assert len(sim["today"]) == 12 and sim["today"][0] == "0"


def test_doubt_about_a_team_doesnt_change_one_games_odds():
    """Each simulated team is a little better or worse than its rating. That's part of a game's usual uncertainty, not extra, so the
    final comes out at the game forecast's odds however much doubt there is."""
    from scipy.stats import norm
    teams = [str(i) for i in range(12)]
    none = pd.DataFrame(columns=["home_id", "away_id", "neutral", "margin"])
    earlier = [*cfp.FIRST, *((k, cfp.FIRST[3 - k][0]) for k in range(4)), (0, 3), (1, 2)]      # the better seed won them all
    for tau in (0.0, 7.0):
        sim = cfp.simulate(teams, teams, dict.fromkeys(teams, "SEC"), none, none, {}, lambda h, a, n, p: 10.0 if h == "0" else -10.0, 15.0,
                           dict.fromkeys(teams, tau), {t: -float(t) for t in teams}, 6.0, n_sims=8000, official=list(range(12)),
                           played_post={frozenset(g): g[0] for g in earlier})
        champ = {t["id"]: t["p_champ"] for t in sim["teams"]}
        assert abs(champ["0"] - norm.cdf(10 / 15)) < 0.012 and abs(champ["0"] + champ["1"] - 1) < 1e-9


def test_prospect_draft_model_is_coherent():
    from hike2vec import prospects
    rng = np.random.default_rng(1)
    n = 3000
    D = pd.DataFrame({c: rng.normal(size=n) for c in prospects.FEATURES})
    order = (D["sh_main"] + D["best_imp"]).rank(ascending=False)
    D["pick_now"], D["drafted"] = order.where(order <= 262), order <= 262
    out = prospects.DraftModel().fit(D).predict(D)
    assert (out["p10"] <= out["p32"] + 1e-12).all() and (out["p32"] <= out["p100"] + 1e-12).all() and (out["p100"] <= out["p300"] + 1e-12).all()
    top = out["draft_value"].sort_values(ascending=False).index[:50]
    assert D.loc[top, "drafted"].mean() > 0.9 and D.loc[top, "pick_now"].median() < 100


def test_prospect_board_metrics_reward_the_right_order():
    from hike2vec import prospects
    rng = np.random.default_rng(0)
    rows = []
    for s in (2020, 2021):
        pick = np.r_[np.arange(1, 101), [np.nan] * 200]
        rows.append(pd.DataFrame({"season": s, "pick_now": pick, "drafted": ~np.isnan(pick), "espn_ovr": np.nan,
                                  "good": np.r_[-np.arange(1, 101), rng.uniform(-400, -150, 200)]}))
    g = pd.concat(rows, ignore_index=True)
    m = prospects._board_metrics(g, "good")
    assert m["auc_drafted"] == 1.0 and m["spearman_pick"] > 0.99 and m["first_round_hits"] == 32


def test_starter_skips_players_no_longer_on_the_roster(monkeypatch):
    from hike2vec import pipeline
    qg = pd.DataFrame({"season": [2026, 2026], "off": ["23", "23"], "passer_id": ["8439", "3116407"], "db": [500, 5],
                       "name": ["A.Rodgers", "M.Rudolph"]})
    hist = {"23": [(2026, "8439")]}
    b = qb.QBBook()
    # released: not on the roster, not on the injury report
    s = pipeline.project_starters(b, hist, [], qg, 2026, {"23": [{"id": "3116407", "rank": 1}]}, ["23"], {"23": {"3116407", "4429955"}})
    assert s["23"]["qb_id"] == "3116407" and s["23"]["usual_status"] == "no longer on the roster"
    # a report that names the starter wins over the last starter
    inj = [{"team_id": "23", "id": "4429955", "pos": "QB", "status": "Active", "detail": "Howard will start Sunday's game.", "date": None}]
    s = pipeline.project_starters(b, hist, inj, qg, 2026, {}, ["23"], {"23": {"8439", "3116407", "4429955"}})
    assert s["23"]["qb_id"] == "4429955"
    # "won't start" is not "will start"
    inj[0]["detail"] = "Howard won't start Sunday."
    s = pipeline.project_starters(b, hist, inj, qg, 2026, {}, ["23"], {"23": {"8439", "3116407", "4429955"}})
    assert s["23"]["qb_id"] == "8439"


def test_starter_returns_from_injury():
    from hike2vec import pipeline
    qg = pd.DataFrame({"season": [2026] * 2, "off": ["26"] * 2, "passer_id": ["D", "L"], "db": [400, 50], "name": ["S.Darnold", "D.Lock"]})
    hist = {"26": [(2026, "D")] * 9 + [(2026, "L")] * 2}
    depth = {"26": [{"id": "D", "rank": 1}, {"id": "L", "rank": 2}]}
    inj = [{"team_id": "26", "id": "D", "pos": "QB", "status": "Active", "detail": "no designation", "date": None},
           {"team_id": "26", "id": "L", "pos": "QB", "status": "Questionable", "detail": "limited", "date": None}]
    s = pipeline.project_starters(qb.QBBook(), hist, inj, qg, 2026, depth, ["26"], {"26": {"D", "L"}})
    assert s["26"]["qb_id"] == "D"
    inj[0]["status"] = "Out"       # still hurt: the fill-in keeps it
    s = pipeline.project_starters(qb.QBBook(), hist, inj, qg, 2026, depth, ["26"], {"26": {"D", "L"}})
    assert s["26"]["qb_id"] == "L"


def test_team_pages(tmp_path, monkeypatch):
    import json

    from hike2vec import share, site
    monkeypatch.setattr(site, "SITE_ROOT", tmp_path)
    monkeypatch.setattr(share, "SITE_ROOT", tmp_path)
    d = tmp_path / "cfb" / "data"
    d.mkdir(parents=True)
    (d / "ratings.json").write_text(json.dumps({"updated": "2026-11-28 05:38 UTC", "teams": [
        {"rank": 1, "team": "Wake Forest", "name": "Wake Forest Demon Deacons", "slug": "wake-forest", "w": 10, "l": 1,
         "conf": "FBS", "div": "ACC", "power": 24.55, "epa_o": 0.2841, "rank_cfp": 8, "p_playoffs": 0.95, "qb": "Gio Lopez"},
        {"rank": 86, "team": "South Dakota State", "slug": "south-dakota-state", "w": 9, "l": 2, "conf": "FCS", "power": 3.0}]}))
    stale = tmp_path / "cfb" / "team" / "gone" / "index.html"
    stale.parent.mkdir(parents=True)
    stale.write_text("old")
    slugs = site.write_team_pages()
    assert slugs["cfb"] == ["wake-forest", "south-dakota-state"] and slugs["nfl"] == [] and not stale.exists()
    page = (tmp_path / "cfb" / "team" / "wake-forest" / "index.html").read_text()
    assert '"/assets/app.js' in page and "<h1>Wake Forest Demon Deacons</h1>" in page
    assert '<link rel="canonical" href="https://hike2vec.com/cfb/team/wake-forest/">' in page
    assert "<td>#1 in Division I</td>" in page and "<td>+0.284</td>" in page and "<td>95 percent</td>" in page
    assert "<td>#86 in Division I</td>" in (tmp_path / "cfb" / "team" / "south-dakota-state" / "index.html").read_text()
    from PIL import Image
    img = tmp_path / "cfb" / "team" / "wake-forest" / "share.png"
    assert Image.open(img).size == (1200, 630)                    # each team page gets its own card
    assert f'content="https://hike2vec.com/cfb/team/wake-forest/share.png?v={share.version(img)}"' in page
    assert 'name="twitter:card" content="summary_large_image"' in page
    site.write_crawl_files({}, slugs)
    assert "/cfb/team/south-dakota-state/</loc>" in (tmp_path / "sitemap.xml").read_text()
    from urllib.robotparser import RobotFileParser
    robots = RobotFileParser()
    robots.parse((tmp_path / "robots.txt").read_text().splitlines())
    assert not any(robots.can_fetch(b, "https://hike2vec.com/") for b in ("GPTBot", "CCBot", "PetalBot"))
    assert all(robots.can_fetch(b, "https://hike2vec.com/") for b in ("Googlebot", "bingbot", "Applebot", "Twitterbot", "Claude-SearchBot"))


def test_share_image_url_follows_the_image(tmp_path, monkeypatch):
    """The league page's preview image URL carries a hash of the image, so it changes whenever the picture does."""
    import json

    from hike2vec import share, site
    monkeypatch.setattr(site, "SITE_ROOT", tmp_path)
    monkeypatch.setattr(share, "SITE_ROOT", tmp_path)
    d = tmp_path / "nfl" / "data"
    d.mkdir(parents=True)

    def publish(updated, leader):
        (d / "ratings.json").write_text(json.dumps({"updated": updated, "label": "Week 13", "teams": [
            {"rank": i + 1, "team": t, "power": 9.0 - i, "p_champ": 0.3 if t == leader else 0.1}
            for i, t in enumerate([leader, "Chiefs", "Lions"])]}))
        S = share.build()
        page = site.league_page("nfl", S["nfl"])
        return S["nfl"]["v"], page

    v1, page = publish("2026-12-02 16:12 UTC", "Bills")
    assert f'content="https://hike2vec.com/nfl/share.png?v={v1}"' in page and v1 == share.version(tmp_path / "nfl" / "share.png")
    assert 'property="og:updated_time" content="2026-12-02T16:12:00Z"' in page
    v2, _ = publish("2026-12-02 22:40 UTC", "Eagles")             # same day, new leader: new image, new URL
    assert v2 != v1


def test_return_curve_and_p_back():
    # two back after a week, one after two, one still out at five weeks; below-average regulars are left out
    ab = pd.DataFrame({"qb_val": [0.1, 0.1, 0.1, 0.1, -0.2], "weeks": [1, 1, 2, 5, 1], "back": [True, True, True, False, True]})
    c = qb.return_curve(ab, weeks=8)
    assert np.allclose(c[:4], [0.0, 0.5, 0.75, 0.75]) and np.allclose(c[4:], 0.75)
    curve = np.array([0.0, 0.3, 0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9])
    assert np.isclose(qb.p_back(curve, 0, 1), 0.3) and qb.p_back(curve, 2, 2) == 0.0
    assert np.isclose(qb.p_back(curve, 2, 4), 1 - 0.3 / 0.5)                 # still out two weeks in
    assert all(np.diff([qb.p_back(curve, 0, k) for k in range(1, 9)]) >= 0)
    assert qb.p_back(curve, 0, 3, ir=True) == 0.0 and np.isclose(qb.p_back(curve, 0, 5, ir=True), 1 - 0.25 / 0.4)


def test_absences_from_starts():
    # team A: R starts eight, misses two, comes back; team B: R starts eight, misses the last two of the season
    rows, games = [], []
    for team, seq in (("A", ["R"] * 8 + ["F", "F", "R"]), ("B", ["S"] * 8 + ["G", "G"])):
        for i, p in enumerate(seq):
            ev = f"{team}{i}"
            games.append({"event_id": ev, "date": f"2025-09-{7 + i:02d}T17:00Z", "season": 2025, "home_pts": 20})
            rows.append({"event_id": ev, "team": team, "qb_id": p, "qb_val": 0.05})
    for g in games:      # one game a week
        d = pd.Timestamp(g["date"])
        g["date"] = (pd.Timestamp("2025-09-07T17:00Z") + pd.Timedelta(days=7 * (d.day - 7))).isoformat()
    ab = qb.absences(pd.DataFrame(rows), pd.DataFrame(games)).set_index("team")
    assert ab.loc["A", "back"] and ab.loc["A", "weeks"] == 2 and ab.loc["A", "qb_id"] == "R"
    assert not ab.loc["B", "back"] and ab.loc["B", "weeks"] == 1


def test_starter_flags_an_injured_regular():
    from hike2vec import pipeline
    qg = pd.DataFrame({"season": [2026] * 2, "off": ["25"] * 2, "passer_id": ["P", "J"], "db": [400, 35], "name": ["B.Purdy", "M.Jones"]})
    hist = {"25": [(2026, "P")] * 10 + [(2026, "J")]}
    inj = [{"team_id": "25", "id": "P", "pos": "QB", "status": "Out", "detail": "ankle", "date": None},
           {"team_id": "25", "id": "J", "pos": "QB", "status": "Active", "detail": "", "date": None}]
    s = pipeline.project_starters(qb.QBBook(), hist, inj, qg, 2026, {}, ["25"], {"25": {"P", "J"}})["25"]
    assert s["qb_id"] == "J" and s["reg_id"] == "P" and s["reg_missed"] == 1 and not s["reg_ir"] and not s["reg_done"]
    inj[0]["detail"] = "Purdy suffered a season-ending ankle injury."
    s = pipeline.project_starters(qb.QBBook(), hist, inj, qg, 2026, {}, ["25"], {"25": {"P", "J"}})["25"]
    assert s["reg_done"]
    inj[0]["status"] = "Active"       # healthy but not starting: benched, no comeback modeled
    s = pipeline.project_starters(qb.QBBook(), hist, inj, qg, 2026, {}, ["25"], {"25": {"P", "J"}})["25"]
    assert "reg_id" not in s


def test_injured_regular_coming_back_lifts_playoff_odds():
    done = pd.DataFrame(columns=["home_id", "away_id", "margin", "date"])
    rem = pd.DataFrame({"home_id": ["2"], "away_id": ["15"], "neutral": [False], "date": ["2027-01-03T18:00Z"]})

    def margin_fn(h, a, neutral, playoff, qh=False, qa=False):
        return 12.0 * (h == "25" and qh) - 12.0 * (a == "25" and qa)
    out = {}
    for name, f in (("out", lambda d: 0.0), ("back", lambda d: 1.0)):
        sim = playoffs.simulate(done, rem, margin_fn, 11.8, {}, 2026, n_sims=2000, back={"25": f})
        out[name] = {t["id"]: t for t in sim["teams"]}["25"]["p_champ"]
    assert out["back"] > 2 * out["out"]
    rd = playoffs.round_dates(done, rem)
    assert [(d - pd.Timestamp("2027-01-03T18:00Z")).days for d in rd] == [7, 14, 21, 35]


def test_questionable_starter_gets_odds():
    from hike2vec import pipeline
    qg = pd.DataFrame({"season": [2026] * 2, "off": ["34"] * 2, "passer_id": ["S", "M"], "db": [400, 20],
                       "name": ["C.Stroud", "D.Mills"]})
    hist = {"34": [(2026, "S")] * 10}
    depth = {"34": [{"id": "S", "rank": 1}, {"id": "M", "rank": 2}]}
    inj = [{"team_id": "34", "id": "S", "pos": "QB", "status": "Questionable", "detail": "knee", "date": None}]
    s = pipeline.project_starters(qb.QBBook(), hist, inj, qg, 2026, depth, ["34"], {"34": {"S", "M"}})["34"]
    assert s["qb_id"] == "S" and s["alt_id"] == "M" and np.isclose(s["p_alt"], 1 - qb.P_START_QUESTIONABLE)
    inj[0]["detail"] = "Stroud will start Sunday."              # named the starter: no second scenario
    s = pipeline.project_starters(qb.QBBook(), hist, inj, qg, 2026, depth, ["34"], {"34": {"S", "M"}})["34"]
    assert s["qb_id"] == "S" and "p_alt" not in s
    # the regular coming back is Questionable: the fill-in stays the pick, the regular is the second scenario
    hist = {"34": [(2026, "S")] * 9 + [(2026, "M")] * 2}
    inj = [{"team_id": "34", "id": "S", "pos": "QB", "status": "Questionable", "detail": "knee", "date": None}]
    s = pipeline.project_starters(qb.QBBook(), hist, inj, qg, 2026, depth, ["34"], {"34": {"S", "M"}})["34"]
    assert s["qb_id"] == "M" and s["alt_id"] == "S" and np.isclose(s["p_alt"], qb.P_RETURN_QUESTIONABLE)
    s = pipeline.project_starters(qb.QBBook(), hist, inj, qg, 2026, depth, ["34"], {"34": {"S", "M"}}, {"S": "full"})["34"]
    assert s["qb_id"] == "M" and np.isclose(s["p_alt"], qb.P_PRACTICE["full"][1])
    s = pipeline.project_starters(qb.QBBook(), {"34": [(2026, "S")] * 10}, inj, qg, 2026, depth, ["34"], {"34": {"S", "M"}}, {"S": "none"})["34"]
    assert s["qb_id"] == "S" and np.isclose(s["p_alt"], 1 - qb.P_PRACTICE["none"][0])


def test_questionable_mix_prices_the_next_game_only():
    from hike2vec import export

    class QBOnly:            # margin = 10 x the gap in quarterback value
        def predict(self, t):
            return 10 * (t["a_qb_val"].to_numpy(float) - t["b_qb_val"].to_numpy(float))
    M, meta = {"net": QBOnly(), "linear": QBOnly()}, {"w_net": 0.1}
    t = pd.DataFrame({"date": ["2026-12-06", "2026-12-13"], "a_team": ["34", "34"], "b_team": ["2", "2"],
                      "a_qb_val": [0.1, 0.1], "a_qb_delta": [0.0, 0.0], "b_qb_val": [0.0, 0.0], "b_qb_delta": [0.0, 0.0]})
    t["pred"] = QBOnly().predict(t)
    st = {"34": {"p_alt": 0.4, "alt_val": -0.2, "alt_delta": -0.3, "alt_new": 0.5}}
    m = export._mix_questionable(M, meta, t, st)
    assert np.isclose(m["pred"].iloc[0], 0.6 * 1.0 + 0.4 * -2.0) and np.isclose(m["pred"].iloc[1], 1.0)
    assert m["p_qb_a"].tolist() == [0.6, 1.0] and m["p_qb_b"].tolist() == [1.0, 1.0]


def test_questionable_regular_return_odds_match_the_forecast():
    from hike2vec import export
    curve = np.array([0.0, 0.3, 0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9])
    G = pd.DataFrame({"season": [2026] * 3, "home_id": ["25"] * 3, "away_id": ["1", "2", "3"], "home_pts": [20] * 3,
                      "date": ["2026-11-15T18:00Z", "2026-11-22T18:00Z", "2026-11-29T18:00Z"]})
    up = pd.DataFrame({"season": [2026] * 2, "home_id": ["25", "4"], "away_id": ["5", "25"],
                       "date": ["2026-12-06T18:00Z", "2026-12-13T18:00Z"]})
    q = {"reg_id": "P", "reg_missed": 2, "alt_id": "P", "p_alt": qb.P_RETURN_QUESTIONABLE}
    f = export._returns({"qb_return": curve, "starters": {"25": q}}, G, up, 2026, ["25"])["25"]
    assert np.isclose(f("2026-12-06T18:00Z"), qb.P_RETURN_QUESTIONABLE)               # the next game
    later = f("2026-12-13T18:00Z")
    assert qb.P_RETURN_QUESTIONABLE < later < 1
    # not Questionable: the curve alone
    q2 = {"reg_id": "P", "reg_missed": 2}
    f2 = export._returns({"qb_return": curve, "starters": {"25": q2}}, G, up, 2026, ["25"])["25"]
    assert np.isclose(f2("2026-12-06T18:00Z"), qb.p_back(curve, 1, 2))     # first missed 11-22, two weeks on


def test_home_punt_spots_flipped_back():
    """ESPN lists home punts from the wrong end of the field in some games; those are mirrored back, others kept."""
    def game(home_punt_yl):
        return pd.DataFrame({
            "down": [3, 4, 3, 4, 3, 4],
            "togo": [8, 8, 6, 6, 5, 5],
            "yl100": [70, home_punt_yl[0], 60, 62, 75, home_punt_yl[1]],
            "yds": [3, 0, -2, 0, 1, 0],
            "off": ["H", "H", "A", "A", "H", "H"],
            "text": ["pass", "X punts 45 yards", "pass", "Y punts 50 yards", "rush", "X punts 40 yards"],
        })
    bad = parse.fix_punt_spots(game((33, 26)), "H")
    assert bad["yl100"].tolist() == [70, 67, 60, 62, 75, 74]    # home punts flipped, away punt untouched
    good = parse.fix_punt_spots(game((67, 74)), "H")
    assert good["yl100"].tolist() == [70, 67, 60, 62, 75, 74]   # already right: left alone


@pytest.mark.skipif(not shutil.which("node"), reason="needs node")
def test_live_page_flips_home_punt_spots_back():
    """The game page reads the feed directly, so it makes the same fix as parse.fix_punt_spots (live.js fixPuntSpots)."""
    src = (Path(__file__).resolve().parents[1] / "docs/assets/js/live.js").read_text()
    m = re.search(r"\nfunction fixPuntSpots\(.*?\n}\n", src, re.S)
    assert m, "fixPuntSpots not found in live.js"

    def plays(home_punt_yl):
        # (down, yards to the end zone at the start, team, text, yards to the end zone where it ended)
        rows = [(3, 70, "H", "pass", 67), (4, home_punt_yl[0], "H", "X punts 45 yards", 78), (3, 60, "A", "pass", 62),
                (4, 62, "A", "Y punts 50 yards", 88), (3, 75, "H", "rush", 74), (4, home_punt_yl[1], "H", "X punts 40 yards", 66)]
        return [{"kind": "special" if "punts" in t else "pass", "low": t.lower(), "s": {"down": d, "yl": yl, "team": tm},
                 "e": {"yl": e, "team": "A" if "punts" in t else tm}} for d, yl, tm, t, e in rows]

    def run(ps):
        js = (f"const isNum = (v) => v !== null && v !== undefined && !Number.isNaN(v);\n{m.group(0)}\n"
              f"const ps = {json.dumps(ps)}; fixPuntSpots(ps, 'H'); console.log(JSON.stringify(ps.map((p) => p.s.yl)));")
        return json.loads(subprocess.run(["node", "-e", js], check=True, capture_output=True, text=True).stdout)

    assert run(plays((33, 26))) == [70, 67, 60, 62, 75, 74]   # home punts flipped, away punt untouched
    assert run(plays((67, 74))) == [70, 67, 60, 62, 75, 74]   # already right: left alone


@pytest.mark.skipif(not shutil.which("node"), reason="needs node")
def test_live_page_skips_zero_score_timeout_rows():
    """A timeout row reading 0-0 mid-game (SF at LAC, Dec 17, 2026) wiped out every score before it on the game page,
    so touchdowns counted 0 points: negative EPA and swings credited to the wrong team. live.js cleanScores cleans the
    score the way epa.prepare does, and a score taken back still comes off."""
    src = (Path(__file__).resolve().parents[1] / "docs/assets/js/live.js").read_text()
    m = re.search(r"\nconst isTry = .*?\nfunction cleanScores\(.*?\n}\n", src, re.S)
    assert m, "isTry and cleanScores not found in live.js"

    def clean(ps, now):
        js = (f"const isNum = (v) => v !== null && v !== undefined && !Number.isNaN(v);\n{m.group(0)}\n"
              f"const ps = {json.dumps(ps)}; cleanScores(ps, {json.dumps(now)});"
              "console.log(JSON.stringify(ps.map((p) => [p.rhs_c, p.ras_c])));")
        return [tuple(x) for x in json.loads(subprocess.run(["node", "-e", js], check=True, capture_output=True, text=True).stdout)]

    def run(rows, now):
        return clean([{"kind": k, "rhs": h, "ras": a} for k, h, a in rows], now)

    for case, want in CLEAN.items():         # the same messy games as epa.prepare
        ps = [{"type": r["type"], "kind": r["kind"], "low": r["text"].lower(), "q": 1, "scoring": r["scoring"], "s": {"team": r["off"]},
               "rhs": r["hs"], "ras": r["as"]} for r in _messy_rows(case)]
        assert clean(ps, {"rhs": want[-1][0], "ras": want[-1][1], "home": "H"}) == want, case

    blip = [("pass", 0, 0), ("pass", 0, 7), ("pass", 7, 7), ("other", 0, 0), ("special", 7, 7), ("rush", 7, 14)]
    assert run(blip, {"rhs": 7, "ras": 14}) == [(0, 0), (0, 7), (7, 7), (7, 7), (7, 7), (7, 14)]
    # the 0-0 row is the feed's newest: the header's score stands in for the next reading
    assert run(blip[:4], {"rhs": 7, "ras": 7}) == [(0, 0), (0, 7), (7, 7), (7, 7)]
    # a touchdown taken back on review: the plays after it read 0-0, so it comes off, timeout row or not
    taken = [("pass", 0, 0), ("pass", 7, 0), ("other", 0, 0), ("rush", 0, 0), ("pass", 3, 0)]
    assert run(taken, {"rhs": 3, "ras": 0}) == [(0, 0), (0, 0), (0, 0), (0, 0), (3, 0)]
    assert run(taken[:3], {"rhs": 0, "ras": 0}) == [(0, 0), (0, 0), (0, 0)]


@pytest.mark.skipif(not shutil.which("node"), reason="needs node")
def test_live_page_names_the_same_players():
    """The game page reads names from the play text too (live.js nflActors, liveStats), so it makes the same fixes as parse.py."""
    src = (Path(__file__).resolve().parents[1] / "docs/assets/js/live.js").read_text()
    src = re.sub(r"^(?:import|export) .*$", "", src, flags=re.M)
    texts = [("pass", "P.Mahomes pass short left intended for T.Kelce INTERCEPTED by T.Watt at PIT 21."),
             ("pass", "Travis Kelce 19 Yd pass from Patrick Mahomes (Harrison Butker Kick)"),
             ("pass", "P.Mahomes pass incomplete short right to T.Kelce. Coverage by 21-Haden."),
             ("pass", "P.Mahomes pass short right to R.Rice for 9 yards. The play was REVERSED. (Shotgun) P.Mahomes pass incomplete to T.Kelce."),
             ("rush", "J.Moore, H.Nourzad and K.Tonga reported in as eligible.  I.Pacheco left end for 60 yards, TOUCHDOWN."),
             ("rush", "(Shotgun) Direct snap to I.Pacheco.  I.Pacheco up the middle to KC 39 for 2 yards (T.Watt)."),
             ("pass", "Patrick Mahomes pass incomplete short left to T.Kelce."),
             ("pass", "T.J. Watt 46 Yrd Interception Return C.Boswell extra point is GOOD, Center-C.Kuntz.")]
    plays = [{"off": "A", "kind": k, "text": t, "low": t.lower(), "epa": 1, "yds": 0} for k, t in texts]
    js = (f"const isNum = (v) => v !== null && v !== undefined, clamp = 0, CFB = false, TEAMS = {{}};\n{src}\n"
          f"const S = liveStats({{home: {{id: 'H'}}, away: {{id: 'A'}}, T: {{}}, plays: {json.dumps(plays)}}});"
          "console.log(JSON.stringify([S.tm.A.to, S.players.map((p) => [p.who.last, p.db.n, p.ru.n, p.tg.n, p.db.epa + p.ru.epa + p.tg.epa])]));")
    out = json.loads(subprocess.run(["node", "-e", js], check=True, capture_output=True, text=True).stdout)
    assert out == [2, [["mahomes", 6, 0, 0, 6], ["kelce", 0, 0, 5, 5], ["pacheco", 0, 2, 0, 2]]]


def test_closing_lines_replace_opening_consensus():
    from hike2vec import lines as LN
    odds = {"items": [{"provider": {"name": "Opening"}, "spread": 4.0}, {"provider": {"name": "consensus"}, "spread": 4.0},
                      {"provider": {"name": "Westgate"}, "spread": -2.5}, {"provider": {"name": "5Dimes.eu"}, "spread": -2.0},
                      {"provider": {"name": "BOVADA.lv"}, "spread": -2.5},
                      {"provider": {"name": "Caesars - Live Odds"}, "spread": 9.5}]}
    assert LN.book_close(odds) == -2.5
    assert LN.book_close({"items": [{"provider": {"name": "consensus"}, "spread": 3.0}]}) is None
    swapped = {"items": [{"provider": {"name": "Westgate"}, "spread": -14.0}, {"provider": {"name": "teamrankings"}, "spread": 14.0}]}
    assert LN.book_close(swapped) is None
    lines = pd.DataFrame({"event_id": ["1", "2", "3"], "home_line": [4.0, -6.0, 18.0], "line_provider": "consensus"})
    out = LN.apply_close(lines, pd.DataFrame({"event_id": ["1", "3"], "home_line": [-2.5, np.nan]}))
    assert out["home_line"].tolist()[:2] == [-2.5, -6.0] and np.isnan(out["home_line"].iloc[2])
    assert lines["home_line"].tolist() == [4.0, -6.0, 18.0]
    # a game the pickcenter never priced still gets its close; one with no usable close stays out
    out = LN.apply_close(lines, pd.DataFrame({"event_id": ["1", "4", "5"], "home_line": [-2.5, 7.0, np.nan]}))
    assert len(out) == 4 and out.set_index("event_id").loc["4", "home_line"] == 7.0
    # the closing total comes along, and a close without one leaves the pickcenter's
    out = LN.apply_close(lines.assign(total_line=[44.0, 41.0, 50.0]),
                         pd.DataFrame({"event_id": ["1", "2", "4"], "home_line": [-2.5, -6.0, 7.0], "total_line": [47.5, np.nan, 39.0]}))
    assert out["total_line"].tolist() == [47.5, 41.0, 50.0, 39.0]


def test_nfl_closes_for_2012_and_2013_come_from_the_schedule(monkeypatch, tmp_path):
    from hike2vec import lines as LN
    from hike2vec import roster
    games = tmp_path / "games.csv"
    games.write_text("season,espn,spread_line,total_line\n2012,11,3.5,44\n2013,12,-7,51.5\n2013,,1,40\n2014,13,6,47\n")
    monkeypatch.setattr(roster, "_file", lambda tag, name, fresh: str(games))
    out = LN.nflverse_close().set_index("event_id")        # its spread is the home team's edge, ours is the betting line
    assert out["home_line"].to_dict() == {"11": -3.5, "12": 7.0} and out["total_line"].to_dict() == {"11": 44.0, "12": 51.5}


def test_moved_nfl_games_are_neutral():
    from hike2vec import geo, pipeline
    assert geo.moved("16", 2010, "Detroit") and geo.moved("25", 2020, "Glendale") and geo.moved("27", 2009, "London")
    assert not geo.moved("8", 2010, "Detroit") and not geo.moved("25", 2020, "Santa Clara") and not geo.moved("25", 2010, "San Francisco")
    g = pd.DataFrame({"home_id": ["16", "16", "8"], "season": 2010, "city": ["Detroit", "Minneapolis", "Detroit"], "neutral": [False, False, True]})
    assert pipeline._neutral(g).tolist() == [True, False, True]


def test_forecast_parts_file():
    """parts.json: each game model's home margin per upcoming game, rounded, with NaN as null."""
    import datetime as dt
    from hike2vec.export import forecast_parts

    class Fixed:
        def __init__(self, v):
            self.v = np.asarray(v, float)

        def predict(self, t):
            return self.v[: len(t)]
    M = {"elo": Fixed([3.012, -1.0]), "linear": Fixed([2.5, float("nan")]), "total": Fixed([44.0, 50.0])}
    t = pd.DataFrame({"event_id": [401, 402]})
    out = forecast_parts(M, t, 0.0, dt.datetime(2026, 12, 11, 15, 0, tzinfo=dt.timezone.utc))
    assert out["side"] == "home" and out["updated"] == "2026-12-11 15:00 UTC"
    assert out["games"] == {"401": {"elo": 3.01, "linear": 2.5}, "402": {"elo": -1.0, "linear": None}}
    assert forecast_parts(M, t.iloc[:0], 0.0, dt.datetime(2026, 12, 11, tzinfo=dt.timezone.utc))["games"] == {}
    json.dumps(out, allow_nan=False)


def test_book_totals_takes_the_opener_and_the_books_close():
    from hike2vec import lines as LN
    new = {"items": [{"provider": {"name": "DraftKings"}, "overUnder": 51.5,
                      "open": {"total": {"american": "49.5"}},
                      "close": {"total": {"american": "51.5"}, "over": {"american": "-114"}, "under": {"american": "-105"}}},
                     {"provider": {"name": "DraftKings - Live Odds"}, "overUnder": 77.5,
                      "open": {"total": {"american": "52.5"}}, "close": {"total": {"american": "77.5"}}}]}
    t = LN.book_totals(new)
    assert (t["total_open"], t["total_close"], t["over_price"], t["under_price"]) == (49.5, 51.5, -114.0, -105.0)
    old = {"items": [{"provider": {"name": "Opening"}, "overUnder": 44.0}, {"provider": {"name": "consensus"}, "overUnder": 40.0},
                     {"provider": {"name": "Bovada"}, "overUnder": 45.5}, {"provider": {"name": "5Dimes"}, "overUnder": 46.5}]}
    t = LN.book_totals(old)                                  # 2014-2016: a separate "Opening" entry
    assert t["total_open"] == 44.0 and t["total_close"] == 46.0 and t["over_price"] != t["over_price"]
    assert LN.book_totals({})["total_close"] != LN.book_totals({})["total_close"]   # nothing listed: NaN


def test_how_a_season_ended():
    from hike2vec.export import bowl_name, season_end
    for note, name in (("R+L CARRIERS NEW ORLEANS BOWL", "New Orleans Bowl"), ("Goodyear Cotton Bowl Classic", "Cotton Bowl"),
                       ("Liberty Mutual Music City Bowl", "Music City Bowl"), ("MAACO BOWL LAS VEGAS", "Las Vegas Bowl"),
                       ("MEINEKE CAR CARE BOWL OF TEXAS", "Texas Bowl"), ("Sheraton Hawai\u02bbi Bowl", "Hawaii Bowl"),
                       ("ROSE BOWL GAME PRESENTED BY VIZIO", "Rose Bowl"), ("HEART OF DALLAS BOWL - PRES. BY PLAINSCAPITAL BANK", "Heart of Dallas Bowl"),
                       ("Pop-Tarts Bowl", "Pop-Tarts Bowl"), ("OUTBACK BOWL", "Outback Bowl"), ("BBVA COMPASS BOWL", "BBVA Compass Bowl"),
                       ("PAPAJOHNS.COM BOWL", "Papajohns.com Bowl")):
        assert bowl_name(note) == name
    end = lambda rnd, note=None, won=False, alive=False, conf="": season_end(rnd, note, won, alive, conf)
    assert end("Divisional") == "Lost divisional round" and end("Conference", conf="NFC") == "Lost NFC title game"
    assert end("Super Bowl", won=True) == "Won Super Bowl" and end("CFP Championship", won=True) == "Won national title"
    assert end("CFP First Round", won=True, alive=True) == "Won CFP first round"
    assert end("Bowl", "Valero Alamo Bowl") == "Lost Alamo Bowl" and end("Bowl") == "Lost bowl game"
    assert end("Bowl", "NCAA DIVISION I FOOTBALL CHAMPIONSHIP - SEMIFINAL") == "Lost FCS semifinal"
    assert end("FCS Playoffs", won=True, alive=True) == "In the FCS playoffs" and end("FCS Playoffs", won=True) == "Won FCS title"
