"""Defender credits from play text (NFL gamebook style and college's styles) and the season values."""
import pandas as pd

from hike2vec import defenders, parse


def test_nfl_credits():
    f = defenders.nfl_credits
    assert f("(Shotgun) P.Mahomes pass short right to T.Kelce to KC 34 for 9 yards (F.Warner; D.Greenlaw).", False, False) == \
        [("F.Warner", "tkl"), ("D.Greenlaw", "tkl")]
    assert f("B.Favre sacked at MIN 28 for -9 yards (S.Ellis).", True, False) == [("S.Ellis", "sack")]
    c = f("(Shotgun) C.Williams sacked at MIN 38 for -9 yards (J.Greenard). FUMBLES (J.Greenard) [J.Greenard], "
          "RECOVERED by MIN-B.Cashman at MIN 45. B.Cashman to CHI 39 for 16 yards (T.Homer).", True, False)
    assert c == [("J.Greenard", "sack"), ("J.Greenard", "ff"), ("J.Greenard", "hit")]   # not the return's tackler
    c = f("J.Flacco pass deep right intended for M.Crabtree INTERCEPTED by J.Bates at BLT 37. J.Bates to BLT 16 for 21 "
          "yards (M.Crabtree).", False, True)
    assert c == [("J.Bates", "int")]
    assert f("S.Darnold pass incomplete deep left to J.Addison [D.Walker].", False, False) == [("D.Walker", "hit")]
    # the period in the receiver's name used to hide who broke up the pass
    assert f("(Shotgun) C.Williams pass incomplete short right to L.Burden (C.Benford).", False, False) == [("C.Benford", "pd")]
    assert f("(Shotgun) J.McCarthy pass incomplete short middle to I.Likely (J.Brown) [F.Warner].", False, False) == \
        [("J.Brown", "pd"), ("F.Warner", "hit")]
    assert f("C.Williams sacked ob at CHI 22 for 0 yards (D.Witherspoon).", True, False) == [("D.Witherspoon", "sack")]
    assert f("(Shotgun) J.Hurts sacked in End Zone for -8 yards, SAFETY (N.Gallimore).", True, False) == [("N.Gallimore", "sack")]
    assert f("P.Sewell sacked ob at CHI 25 for -1 yards (sack split by A.Booker and J.Sanborn).", True, False) == \
        [("A.Booker", "sack"), ("J.Sanborn", "sack")]
    assert f("T.J. Watt 46 Yrd Interception Return C.Boswell extra point is GOOD, Center-C.Kuntz.", False, True) == [("T.J. Watt", "int")]


def test_college_credits():
    f = defenders.college_credits
    assert f("Darryl Fields rush for 3 yards to the WshSt 41, tackled by Deone Bucannon and Hallston Higgins.", False, False) == \
        [("Deone Bucannon", "tkl"), ("Hallston Higgins", "tkl")]
    assert f("(06:47) Shotgun #6 D.Dupree rush middle for 3 yards gain to the ILL43 (#36 T.Durojaiye; #7 M.Bailey)", False, False) == \
        [("T.Durojaiye", "tkl"), ("M.Bailey", "tkl")]
    assert f("(11:02) #1 K.Taylor sacked for loss of 4 yards to the State10 (#99 T.Green, #11 X.Griffin)", True, False) == \
        [("T.Green", "sack"), ("X.Griffin", "sack")]
    assert f("Jawon Pass sacked by Xavier McKinney and Anfernee Jennings for a loss of 6 yards", True, False) == \
        [("Xavier McKinney", "sack"), ("Anfernee Jennings", "sack")]
    assert f("#10 B.Griffis pass intercepted by #0 T.McDuffie at CENCON39 broken up by #14 J.Leavell #0 T.McDuffie return "
             "30 yards to the CENCON09 (#10 B.Griffis)", False, True) == [("T.McDuffie", "int"), ("J.Leavell", "pd")]
    assert f("#15 C.Harrell pass incomplete short right thrown to CLT49 QB hurried by #98 T.Brazell and #44 P.Carr", False, False) == \
        [("T.Brazell", "hit"), ("P.Carr", "hit")]


def test_shared_initial_is_not_guessed():
    R = parse.Roster()
    R.add("Quinnen Williams", "1")
    R.add("Quincy Williams", "2")
    R.add("C.J. Mosley", "3")
    assert defenders._find(R, "Q.Williams") is None
    assert defenders._find(R, "C.Mosley") == "3"
    assert defenders._find(R, "C.J. Mosley") == "3"      # a full name, not an initial


def _game_rosters(players):
    Rg = {}
    for ev, team, name, aid in players:
        Rg.setdefault((ev, team), parse.Roster()).add(name, aid)
    return Rg


def test_shared_name_settled_by_the_other_form_in_the_game():
    # "Co" fits only Connor, so in the same game the bare "C" is Cameron
    Rg = _game_rosters([("e1", "23", "Cameron Heyward", "cam"), ("e1", "23", "Connor Heyward", "con")])
    parsed = [("e1", 2022, "23", [("C.Heyward", "sack")]), ("e1", 2022, "23", [("Co.Heyward", "tkl")])]
    box = pd.DataFrame(columns=["event_id", "athlete_id", "tackles", "sacks", "qb_hits"])
    sh = defenders.shared_names(parsed, Rg, box)
    assert sh[("e1", "23", ("c", "heyward"))] == "cam"


def test_shared_name_settled_by_the_box_score():
    # "Q" and "Qu" both fit Quinnen and Quincy; the box score says which is which
    players, parsed, box = [], [], []
    for ev in ("e1", "e2", "e3"):
        players += [(ev, "20", "Quinnen Williams", "qn"), (ev, "20", "Quincy Williams", "qc")]
        parsed += [(ev, 2022, "20", [("Q.Williams", "sack")]), (ev, 2022, "20", [("Q.Williams", "hit")])]
        parsed += [(ev, 2022, "20", [("Qu.Williams", "tkl")])] * 6
        box += [(ev, "qn", 2.0, 1.0, 2.0), (ev, "qc", 6.0, 0.0, 0.0)]
    box = pd.DataFrame(box, columns=["event_id", "athlete_id", "tackles", "sacks", "qb_hits"])
    sh = defenders.shared_names(parsed, _game_rosters(players), box)
    assert sh[(2022, "20", ("q", "williams"))] == "qn"
    assert sh[(2022, "20", ("qu", "williams"))] == "qc"
    # a box score that can't tell them apart leaves both uncredited
    even = box.assign(tackles=4.0, sacks=0.5, qb_hits=1.0)
    assert defenders.shared_names(parsed, _game_rosters(players), even) == {}


def test_values_split_and_discount_tackles():
    C = pd.DataFrame([
        ("e1", 2025, "9", "a", "sack", 1.0, 2.0, True, "pass"),
        ("e1", 2025, "9", "b", "hit", 1.0, 2.0, True, "pass"),
        ("e2", 2025, "9", "c", "tkl", 1.0, 0.8, True, "rush"),
        ("e3", 2025, "9", "c", "tkl", 1.0, -1.5, False, "rush"),     # a long run: no credit, no blame
    ], columns=["event_id", "season", "team_id", "athlete_id", "role", "share", "dval", "made", "kind"])
    v = defenders.play_values(C).set_index(["event_id", "athlete_id"])["pts"]
    assert abs(v[("e1", "a")] - 2.0 * 1.0 / 1.5) < 1e-9 and abs(v[("e1", "b")] - 2.0 * 0.5 / 1.5) < 1e-9
    assert abs(v[("e2", "c")] - 0.8 * defenders.TACKLE) < 1e-9
    assert ("e3", "c") not in v.index
    assert abs(defenders.rate(10.0, 4, 0.5) - (10 + defenders.PRIOR_G * 0.5) / (4 + defenders.PRIOR_G)) < 1e-12
