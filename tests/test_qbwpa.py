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
     "enforced at BLT 32 - No Play.", ("run", "def_penalty_other", "L.Jackson")),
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
        P[c] = P[c].fillna(False).astype(bool) if c in P else False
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
    assert w["pass"] == w["scramble"] == w["run"] == w["def_penalty"] == w["def_penalty_other"] == 1.0
    assert 0 < w["sack"] < 1 and w["sack_fumble"] == w["sack"]
    assert w["presnap"] == w["kneel"] == w["spike"] == w["half_end"] == w["period_end"] == w["gap"] == w["other"] == 0.0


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
    st = Q.summarize(q, league=0.01).set_index("qb_id")["per_play_steady"]
    assert st["a"] == pytest.approx((0.06 + Q.K_STEADY * 0.01) / (4 + Q.K_STEADY))   # pulled hard toward the league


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
                 togo=10, yl100=np.linspace(75, 40, n), ep=1.0, epa=np.nan, success=np.nan, hs_c=0.0, as_c=0.0, home_id="1")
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


@pytest.fixture(scope="module")
def fitted():
    from hike2vec import epa, winprob
    model, ep_model = winprob.load(), epa.load_model()
    if model is None or ep_model is None:
        pytest.skip("no trained win probability model")
    return model, ep_model


def _game(rows, home_pts=24, away_pts=17, works=True):
    """A made-up game from short row specs: KC (id 1) at home against DEN (id 2). Each row gives off, q, clock, down,
    togo, yl100, kind, text, and the running score (hs, as) after it; P.Mahomes (id 15) is KC's passer. ``works``:
    whether the plays add expected points."""
    P = pd.DataFrame(rows)
    n = len(P)
    P["event_id"], P["i"], P["season"], P["home_id"] = "9", np.arange(n), 2026, "1"
    P["half"] = np.where(P["q"] <= 2, 1, np.where(P["q"] <= 4, 2, 3))
    from hike2vec import epa
    P["hsec"] = epa.half_secs(P["q"], P["clock"])
    P["hs_c"], P["as_c"] = P.pop("hs").astype(float), P.pop("as").astype(float)
    ok = P["down"].between(1, 4)
    P["ep"] = np.nan
    P.loc[ok, "ep"] = epa.load_model().predict(epa._X(P.loc[ok, "down"], P.loc[ok, "togo"], P.loc[ok, "yl100"],
                                                      P.loc[ok, "hsec"]))
    P["pts_off"] = 0.0
    P["epa"], P["success"] = (0.5, 1.0) if works else (-0.5, 0.0)
    for c in ("sack", "scramble", "kneel", "spike", "no_play"):
        P[c] = False
    mahomes = P["text"].str.startswith("P.Mahomes") & P["kind"].isin(["pass", "rush"])
    for c, v in (("passer", "P.Mahomes"), ("passer_id", "15")):
        P[c] = pd.array([v if m and k == "pass" else None for m, k in zip(mahomes, P["kind"])], dtype="string")
    for c, v in (("rusher", "P.Mahomes"), ("rusher_id", "15")):
        P[c] = pd.array([v if m and k == "rush" else None for m, k in zip(mahomes, P["kind"])], dtype="string")
    P["off"] = P["off"].astype("string")
    G = pd.DataFrame({"event_id": ["9"], "home_id": ["1"], "away_id": ["2"], "home_abbr": ["KC"], "away_abbr": ["DEN"],
                      "neutral": [False], "home_pts": [home_pts], "away_pts": [away_pts]})
    return P, G


def _row(off, q, clock, down, togo, yl, kind, text, hs, as_):
    return dict(off=off, q=q, clock=clock, down=down, togo=togo, yl100=yl, kind=kind, text=text, hs=hs, **{"as": as_})


# KC drives, P.Mahomes throws a 20-yard touchdown, KC kicks off; DEN then has the ball
DRIVE = [_row("1", 2, 600, 1, 10, 40, "pass", "P.Mahomes pass short right to T.Kelce for 20 yards.", 7, 7),
         _row("1", 2, 560, 1, 10, 20, "pass", "P.Mahomes pass short left to X.Worthy for 20 yards, TOUCHDOWN. "
              "H.Butker extra point is GOOD.", 14, 7)]
KICK = _row("1", 2, 555, 0, 0, 65, "special", "H.Butker kicks 65 yards from KC 35 to end zone, Touchback.", 14, 7)
ONSIDE = _row("1", 2, 555, 0, 0, 65, "special", "H.Butker kicks onside 12 yards from KC 35 to KC 47. RECOVERED by "
              "KC-J.Watson.", 14, 7)
AFTER_KICK = [_row("2", 2, 555, 1, 10, 75, "rush", "J.Williams up the middle to DEN 28 for 3 yards.", 14, 7),
              _row("2", 3, 900, 1, 10, 75, "rush", "J.Williams up the middle to DEN 30 for 5 yards.", 14, 7)]
AFTER_ONSIDE = [_row("1", 2, 555, 1, 10, 53, "pass", "P.Mahomes pass short left to T.Kelce for 8 yards.", 14, 7),
                _row("2", 3, 900, 1, 10, 75, "rush", "J.Williams up the middle to DEN 30 for 5 yards.", 14, 7)]


def test_a_touchdown_ends_at_the_average_kickoff_not_the_onside_recovery(fitted):
    model, ep_model = fitted
    a = Q.plays(*_game(DRIVE + [KICK] + AFTER_KICK), pre=pd.Series({"9": 0.0}), model=model, ep_model=ep_model)
    b = Q.plays(*_game(DRIVE + [ONSIDE] + AFTER_ONSIDE), pre=pd.Series({"9": 0.0}), model=model, ep_model=ep_model)
    td_a, td_b = a.set_index("i").loc[1], b.set_index("i").loc[1]
    assert td_a["after_kind"] == td_b["after_kind"] == "kickoff"
    # the onside recovery isn't the quarterback's (both games' average kickoff start is the 25: one touchback, and
    # onside kicks don't count toward the average)
    assert td_a["wp_after"] == pytest.approx(td_b["wp_after"])
    assert td_a["qbwpa"] > 0


def test_timeouts_after_the_whistle_and_overtime_coin_flips_dont_count(fitted):
    model, ep_model = fitted
    plays = [_row("1", 4, 30, 1, 10, 40, "pass", "P.Mahomes pass short right to T.Kelce for 5 yards.", 14, 14),
             _row("1", 4, 25, 2, 5, 35, "pass", "P.Mahomes pass incomplete deep left to X.Worthy.", 14, 14),
             _row("2", 5, 600, 1, 10, 75, "rush", "J.Williams up the middle to DEN 30 for 5 yards.", 14, 14)]
    timeout = _row("1", 4, 25, -1, 0, 0, "other", "Timeout #1 by DEN at 00:25.", 14, 14)
    pre = pd.Series({"9": 0.0})
    a = Q.plays(*_game(plays, 20, 14), pre=pre, model=model, ep_model=ep_model)
    b = Q.plays(*_game(plays[:1] + [timeout] + plays[1:], 20, 14), pre=pre, model=model, ep_model=ep_model)
    assert a["wp_after"].iloc[0] == pytest.approx(b["wp_after"].iloc[0])
    assert b["after_kind"].iloc[1] == "period_end" and b["w"].iloc[1] == 0 and b["qbwpa"].iloc[1] == 0


def test_a_play_isnt_credited_for_raising_the_models_opinion_of_the_team(fitted):
    # the model reads plays that worked as a sign of a better team, so the next snap's chances depend on the plays
    # before it. The first play's own credit is measured with that opinion held where it was before the snap.
    model, ep_model = fitted
    plays = [_row("1", 1, 800, 1, 10, 60, "pass", "P.Mahomes pass short right to T.Kelce for 5 yards.", 0, 0),
             _row("1", 1, 760, 2, 5, 55, "pass", "P.Mahomes pass short left to X.Worthy for 8 yards.", 0, 0),
             _row("1", 1, 720, 1, 10, 47, "pass", "P.Mahomes pass incomplete deep left to X.Worthy.", 0, 0)]
    kw = dict(pre=pd.Series({"9": 0.0}), model=model, ep_model=ep_model)
    good, bad = (Q.plays(*_game(plays, works=w), **kw).set_index("i") for w in (True, False))
    assert good.loc[1, "wp"] > bad.loc[1, "wp"]
    assert good.loc[0, "wp_after"] == pytest.approx(bad.loc[0, "wp_after"])


def test_fourth_down_plays_are_measured_from_going_for_it(fitted):
    model, ep_model = fitted
    plays = [_row("1", 3, 400, 3, 6, 50, "pass", "P.Mahomes pass short right to T.Kelce for 5 yards.", 10, 10),
             _row("1", 3, 360, 4, 1, 45, "pass", "P.Mahomes pass short right to T.Kelce for 2 yards.", 10, 10),
             _row("1", 3, 330, 1, 10, 43, "pass", "P.Mahomes pass incomplete short left to X.Worthy.", 10, 10),
             _row("2", 4, 100, 1, 10, 75, "rush", "J.Williams up the middle to DEN 30 for 5 yards.", 10, 17)]
    out = Q.plays(*_game(plays, 10, 17), pre=pd.Series({"9": 0.0}), model=model, ep_model=ep_model).set_index("i")
    assert out["wp_go"].isna().tolist() == [True, False, True, True]
    sneak = out.loc[1]
    assert sneak["base"] == sneak["wp_go"] and sneak["qbwpa"] == pytest.approx(sneak["wp_after"] - sneak["wp_go"])
    assert sneak["wp_go"] > sneak["wp"]                     # 4th and 1 near midfield: going is worth more than average
    assert 0 < sneak["qbwpa"] < sneak["dwp"]


def test_qb_term_is_the_forecasts_quarterback_part():
    from hike2vec import qb
    games = pd.DataFrame({"event_id": [1, 2], "home_id": ["10", "30"], "away_id": ["20", "40"]})
    qbp = pd.DataFrame({"event_id": ["1", "1", "2"], "team": ["10", "20", "30"],
                        "qb_val": [0.15, -0.05, 0.10], "qb_delta": [0.0, -0.10, 0.02]})
    t = Q.qb_term(games, qbp, {"d_qb_val": 12.0, "d_qb_delta": 14.0, "d_elo": 0.03})
    assert t.loc["1"] == pytest.approx(12.0 * 0.20 + 14.0 * 0.10)
    # a game without a listed starter gets the prior rating and no gap, the way the game model fills it
    assert t.loc["2"] == pytest.approx(12.0 * (0.10 - qb.PRIOR) + 14.0 * 0.02)


def test_targets_credit_the_receiver_with_the_play_the_way_a_quarterback_is_measured():
    W = pd.DataFrame({"event_id": ["g1"] * 7, "i": range(7), "season": 2026, "off": "1",
                      "wp": [0.50, 0.50, 0.50, 0.40, 0.50, 0.50, 0.60],
                      "wp_after": [0.55, 0.45, 0.70, 0.60, 0.40, 0.52, 0.57],
                      "wp_go": [np.nan, np.nan, np.nan, 0.45, np.nan, np.nan, np.nan],
                      "after_kind": ["play", "play", "play", "play", "half_end", "play", "play"]})
    P = pd.DataFrame({"event_id": ["g1"] * 7, "i": range(7),
                      "kind": ["pass", "pass", "pass", "pass", "pass", "rush", "pass"],
                      "target_id": ["r1", None, "r1", "r2", "r1", None, "r2"],
                      "sack": [False, True, False, False, False, False, False],
                      "no_play": [False, False, True, False, False, False, False]})
    t = Q.targets(W, P)
    # the sack, the play a flag wiped out, the snap cut off by halftime, and the run don't count
    assert t["i"].tolist() == [0, 3, 6]
    # the 4th-down catch is measured from the chance of going for it
    assert t["wpa"].tolist() == pytest.approx([0.05, 0.15, -0.03])
    s = Q.summarize_targets(t, league=0.01).set_index("target_id")
    assert s.loc["r2", "targets"] == 2 and s.loc["r2", "wpa"] == pytest.approx(0.12)
    assert s.loc["r1", "per_target_steady"] == pytest.approx((0.05 + Q.K_STEADY_TGT * 0.01) / (1 + Q.K_STEADY_TGT))
