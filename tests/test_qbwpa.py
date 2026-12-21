"""Quarterback win probability added (hike2vec/qbwpa.py): which plays count for the quarterback, at what weight, how
penalties are read, and how the change in win probability is measured."""
import numpy as np
import pandas as pd
import pytest

from hike2vec import qbwpa as Q


@pytest.mark.parametrize("text,want", [
    ("(Shotgun) P.Mahomes pass incomplete deep right to X.Worthy.PENALTY on DEN-R.Moss, Defensive Pass Interference, "
     "40 yards, enforced at KC 47 - No Play.", ("dropback", "def_penalty", "P.Mahomes")),
    ("(Shotgun) C.Stroud sacked at HST 14 for -9 yards (A.Highsmith).PENALTY on PIT-A.Highsmith, Roughing the Passer, "
     "15 yards, enforced at HST 23 - No Play.", ("dropback", "def_penalty", "C.Stroud")),
    ("(Shotgun) PENALTY on KC-J.Simmons, False Start, 5 yards, enforced at LAC 43 - No Play.", (None, "presnap", None)),
    ("(Shotgun) PENALTY on BLT, Delay of Game, 5 yards, enforced at KC 30 - No Play.", (None, "presnap", None)),
    ("(Shotgun) J.Winston pass short middle to T.Tracy to GB 18 for 5 yards (N.Stackhouse).PENALTY on NYG-A.Thomas, "
     "Offensive Holding, 10 yards, enforced at GB 23 - No Play.", ("dropback", "off_penalty", "J.Winston")),
    ("(Shotgun) K.Kolb pass short right to B.Celek. PENALTY on PHI, Illegal Formation, 5 yards, enforced at PHI 32 - "
     "No Play.", ("dropback", "off_penalty", "K.Kolb")),          # a team foul isn't the quarterback's own
    ("(Shotgun) B.Bortles pass short right to M.Lewis for 12 yards. PENALTY on JAX-B.Bortles, Delay of Game, 5 yards, "
     "enforced at NE 44 - No Play.", ("dropback", "qb_penalty", "B.Bortles")),
    ("(Shotgun) A.Smith pass incomplete short middle to T.McLaurin. Penalty on WAS-C.Lucas, Illegal Formation, "
     "offsetting, enforced at WAS 15 - No Play. Penalty on SF-J.Ward, Defensive Pass Interference, offsetting.",
     ("dropback", "offsetting", "A.Smith")),
    ("D.Brees pass incomplete short left to R.Meachem. PENALTY on NO-M.Colston, Unnecessary Roughness, 15 yards, "
     "enforced at ARZ 35 - No Play. Penalty on ARZ-M.Adams, Defensive Holding, superseded.",
     ("dropback", "off_penalty", "D.Brees")),
    ("(Shotgun) Penalty on IND, Delay of Game, declined.", (None, None, None)),
    ("(12:04) (Shotgun) L.Jackson right end to BLT 40 for 8 yards. PENALTY on CIN-B.Hill, Defensive Holding, 5 yards, "
     "enforced at BLT 32 - No Play.", ("run", "def_penalty", "L.Jackson")),
    ("(Shotgun) J.Allen pass short left to S.Diggs for 9 yards.", (None, None, None)),      # no flag at all
])
def test_penalty_reads_the_flag_and_the_play_it_wiped_out(text, want):
    teams = {"P.Mahomes": ("KC", "DEN"), "C.Stroud": ("HOU", "PIT"), "J.Winston": ("NYG", "GB"),
             "K.Kolb": ("PHI", "GB"), "B.Bortles": ("JAX", "NE"), "A.Smith": ("WSH", "SF"), "D.Brees": ("NO", "ARI"),
             "L.Jackson": ("BAL", "CIN")}
    off, de = next((v for k, v in teams.items() if k in text), ("LAC", "KC"))
    assert Q.penalty(text, off, de) == want


def test_lost_fumble_checks_who_recovered():
    assert Q.lost_fumble("J.Allen sacked. FUMBLES (R.Lopez), RECOVERED by ARZ-J.Jones at ARZ 29.", "BUF", "ARI")
    assert not Q.lost_fumble("K.Warner sacked. FUMBLES (A.Brown), recovered by ARZ-M.Gandy at ARZ 5.", "ARI", "PHI")
    assert not Q.lost_fumble("J.Brissett FUMBLES (Aborted) at IND 24, and recovers at IND 24.", "IND", "HOU")


def test_after_flips_for_the_other_team_and_ends_with_the_result():
    ev = ["a", "a", "a", "a", "b", "b"]
    off = ["h", "h", "v", "v", "x", "y"]
    q = [1, 2, 3, 4, 3, 4]
    wp = np.array([0.5, 0.6, 0.3, 0.2, 0.5, 0.5])
    won = [1, 1, 0, 0, np.nan, np.nan]
    out, half_end = Q.after(ev, off, q, wp, won)
    assert out.tolist() == pytest.approx([0.6, 0.7, 0.2, 0.0, 0.5, 0.5])   # tie: 0.5 after the last play
    assert half_end.tolist() == [False, True, False, False, False, False]


def _plays():
    """One game: KC (home, id 1) has the ball, DEN (id 2) defends. P.Mahomes has 10 dropbacks, so he's a quarterback;
    I.Pacheco is a running back."""
    rows = [dict(kind="pass", passer="P.Mahomes", passer_id="15", text="P.Mahomes pass short left to T.Kelce for 5 yards.")
            for _ in range(8)]
    rows += [
        dict(kind="pass", passer="P.Mahomes", passer_id="15", sack=True,
             text="P.Mahomes sacked at KC 30 for -7 yards (N.Bonitto)."),
        dict(kind="pass", passer="P.Mahomes", passer_id="15", sack=True,
             text="P.Mahomes sacked at KC 30 for -7 yards. FUMBLES (N.Bonitto), RECOVERED by DEN-Z.Allen at KC 28."),
        dict(kind="pass", passer="P.Mahomes", passer_id="15", scramble=True,
             text="P.Mahomes scrambles right end to KC 40 for 10 yards."),
        dict(kind="rush", rusher="P.Mahomes", rusher_id="15", text="P.Mahomes left end to KC 45 for 5 yards."),
        dict(kind="rush", rusher="I.Pacheco", rusher_id="22", text="I.Pacheco up the middle to KC 48 for 3 yards."),
        dict(kind="rush", rusher="P.Mahomes", rusher_id="15", kneel=True, text="P.Mahomes kneels to KC 47 for -1 yards."),
        dict(kind="penalty", no_play=True, text="P.Mahomes pass incomplete deep right to X.Worthy. PENALTY on DEN-R.Moss, "
             "Defensive Pass Interference, 40 yards, enforced at KC 47 - No Play."),
        dict(kind="penalty", no_play=True, text="PENALTY on KC-J.Simmons, False Start, 5 yards, enforced at DEN 43 - No Play."),
        dict(kind="pass", passer="P.Mahomes", passer_id="15", no_play=True, text="P.Mahomes pass short left to T.Kelce "
             "for 9 yards. PENALTY on KC-J.Thuney, Offensive Holding, 10 yards, enforced at DEN 40 - No Play."),
    ]
    P = pd.DataFrame(rows)
    for c in ("sack", "scramble", "kneel", "spike", "no_play"):
        P[c] = P[c].fillna(False) if c in P else False
    for c in ("passer", "passer_id", "rusher", "rusher_id"):
        P[c] = P[c].astype("string") if c in P else pd.Series(pd.NA, index=P.index, dtype="string")
    P["event_id"], P["off"], P["i"] = "9", "1", np.arange(len(P))
    G = pd.DataFrame({"event_id": ["9"], "home_id": ["1"], "away_id": ["2"], "home_abbr": ["KC"], "away_abbr": ["DEN"]})
    return P, G


def test_classify_names_the_quarterback_and_the_play_type():
    P, G = _plays()
    c = Q.classify(P, G)
    assert c["qb_type"].tolist() == ["pass"] * 8 + ["sack", "sack_fumble", "scramble", "run", "other", "kneel",
                                                    "def_penalty", "presnap", "off_penalty"]
    ids = [None if pd.isna(x) else x for x in c["qb_id"]]
    assert ids == ["15"] * 12 + [None, "15", "15", None, "15"]    # the flag's passer, found by name


def test_weights_follow_the_plan():
    w = Q.WEIGHTS
    assert w["pass"] == w["scramble"] == w["run"] == w["def_penalty"] == 1.0
    assert 0 < w["sack"] < 1 and w["sack_fumble"] == w["sack"]
    assert w["presnap"] == w["kneel"] == w["spike"] == w["half_end"] == w["other"] == 0.0


def test_summarize_counts_only_plays_with_weight():
    q = pd.DataFrame({"qb_id": ["a"] * 5 + ["b"], "event_id": ["g1", "g1", "g2", "g2", "g2", "g1"],
                      "qb_type": ["pass", "sack", "def_penalty", "kneel", "run", "pass"],
                      "w": [1.0, 0.75, 1.0, 0.0, 1.0, 1.0], "dwp": [0.10, -0.04, 0.02, 0.01, -0.03, 0.05]})
    q["qbwpa"] = q["w"] * q["dwp"]
    s = Q.summarize(q).set_index("qb_id")
    assert s.loc["a", "plays"] == 4 and s.loc["a", "games"] == 2          # the kneel doesn't count
    assert s.loc["a", "qbwpa"] == pytest.approx(0.10 - 0.03 + 0.02 - 0.03)
    assert s.loc["a", "per_play_pts"] == pytest.approx(100 * 0.06 / 4)
    assert (s.loc["a", ["dropbacks", "sacks", "runs", "penalties"]].tolist() == [2, 1, 1, 1])
    g = Q.summarize(q, ["qb_id", "event_id"])
    assert "games" not in g and len(g) == 3


def test_plays_end_to_end_with_the_fitted_model():
    """The made-up game through the fitted win probability model: the home team's changes add up to its result minus
    its chance before the first snap, the last snap before halftime counts zero, and the rest get their weights."""
    from hike2vec import winprob
    model = winprob.load()
    if model is None:
        pytest.skip("no trained win probability model")
    P, G = _plays()
    n = len(P)
    q = np.r_[np.full(n - 3, 1), 2, 3, 4]                    # the flag drawn by P.Mahomes is the half's last snap
    P = P.assign(season=2026, q=q, half=np.where(q <= 2, 1, 2), clock=np.linspace(800, 100, n), hsec=900.0, down=1,
                 togo=10, yl100=np.linspace(75, 40, n), ep=1.0, hs_c=0.0, as_c=0.0, home_id="1")
    P.loc[n - 2, "off"] = "2"                                # the false start is the road team's
    G = G.assign(neutral=False, home_pts=24, away_pts=17)
    out = Q.plays(P, G, pre=pd.Series({"9": 3.0}), model=model)
    assert len(out) == n and out["i"].tolist() == list(range(n))
    home = np.where(out["off"] == "1", 1.0, -1.0)
    assert (home * out["dwp"]).sum() == pytest.approx(1.0 - out["wp"].iloc[0])
    assert out["qb_type"].iloc[n - 3] == "half_end" and out["w"].iloc[n - 3] == 0
    assert out["w"].tolist() == [1.0] * 8 + [0.75, 0.75, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    assert np.allclose(out["qbwpa"], out["w"] * out["dwp"])
    more = Q.plays(P, G, pre=pd.Series({"9": 3.0}), model=model, weights={"sack": 1.0, "off_penalty": 1.0})
    assert more["w"].iloc[8] == 1.0 and more["w"].iloc[n - 1] == 1.0 and more["w"].iloc[9] == 0.75
