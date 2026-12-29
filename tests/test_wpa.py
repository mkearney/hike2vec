"""Win probability added (hike2vec/swings.py and hike2vec/wpa.py): how a play's change in win probability is measured,
who gets named on it and for how much, how the rest is split by snaps, and how a season's number is put together."""
import numpy as np
import pandas as pd
import pytest

from hike2vec import swings, wpa


@pytest.mark.parametrize("text,want", [
    ("(Shotgun) P.Mahomes pass incomplete deep right to X.Worthy.PENALTY on DEN-R.Moss, Defensive Pass Interference, "
     "40 yards, enforced at KC 47 - No Play.", ("dropback", "defense", "P.Mahomes")),
    ("(Shotgun) C.Stroud sacked at HST 14 for -9 yards (A.Highsmith).PENALTY on PIT-A.Highsmith, Roughing the Passer, "
     "15 yards, enforced at HST 23 - No Play.", ("dropback", "defense", "C.Stroud")),
    ("(Shotgun) PENALTY on KC-J.Simmons, False Start, 5 yards, enforced at LAC 43 - No Play.", (None, "presnap", None)),
    ("(Shotgun) PENALTY on BLT, Delay of Game, 5 yards, enforced at KC 30 - No Play.", (None, "presnap", None)),
    ("(Shotgun) J.Winston pass short middle to T.Tracy to GB 18 for 5 yards (N.Stackhouse).PENALTY on NYG-A.Thomas, "
     "Offensive Holding, 10 yards, enforced at GB 23 - No Play.", ("dropback", "offense", "J.Winston")),
    ("(Shotgun) K.Kolb pass short right to B.Celek. PENALTY on PHI, Illegal Formation, 5 yards, enforced at PHI 32 - "
     "No Play.", ("dropback", "offense", "K.Kolb")),          # a team foul isn't the quarterback's own
    ("(Shotgun) B.Bortles pass short right to M.Lewis for 12 yards. PENALTY on JAX-B.Bortles, Delay of Game, 5 yards, "
     "enforced at NE 44 - No Play.", ("dropback", "own", "B.Bortles")),
    ("(Shotgun) A.Smith pass incomplete short middle to T.McLaurin. Penalty on WAS-C.Lucas, Illegal Formation, "
     "offsetting, enforced at WAS 15 - No Play. Penalty on SF-J.Ward, Defensive Pass Interference, offsetting.",
     ("dropback", "offsetting", "A.Smith")),
    ("D.Brees pass incomplete short left to R.Meachem. PENALTY on NO-M.Colston, Unnecessary Roughness, 15 yards, "
     "enforced at ARZ 35 - No Play. Penalty on ARZ-M.Adams, Defensive Holding, superseded.",
     ("dropback", "offense", "D.Brees")),
    ("(Shotgun) Penalty on IND, Delay of Game, declined.", (None, None, None)),
    ("(12:04) (Shotgun) L.Jackson right end to BLT 40 for 8 yards. PENALTY on CIN-B.Hill, Defensive Holding, 5 yards, "
     "enforced at BLT 32 - No Play.", ("run", "defense", "L.Jackson")),
    ("(3:04) #7 T.Hill at quarterback. (Shotgun) T.Hill right end to KC 40 for 8 yards. PENALTY on KC-N.Bolton, Defensive "
     "Holding, 5 yards, enforced at KC 48 - No Play.", ("run", "defense", "T.Hill")),       # a note before the play
    ("(Shotgun) J.Allen pass short left to S.Diggs for 9 yards.", (None, None, None)),      # no flag at all
])
def test_penalty_reads_the_flag_and_the_play_it_wiped_out(text, want):
    teams = {"P.Mahomes": ("KC", "DEN"), "C.Stroud": ("HOU", "PIT"), "J.Winston": ("NYG", "GB"),
             "K.Kolb": ("PHI", "GB"), "B.Bortles": ("JAX", "NE"), "A.Smith": ("WSH", "SF"), "D.Brees": ("NO", "ARI"),
             "L.Jackson": ("BAL", "CIN")}
    off, de = next((v for k, v in teams.items() if k in text), ("LAC", "KC"))
    assert wpa.penalty(text, off, de) == want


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


def test_the_quarterbacks_job_on_every_play():
    P, G = _plays()
    q = wpa.quarterback(P, G)
    # sacks, his scramble, his own run, and the flag his throw drew are his. A handoff, a kneel, a false start, and a
    # teammate's holding aren't
    none = lambda s: [None if pd.isna(a) else a for a in s]      # noqa: E731
    assert none(q["job"]) == ["pass"] * 8 + ["sack", "sack", "scramble", "qb_run", None, None, "qb_flag", None, None]
    assert none(q["qb_id"]) == ["15"] * 12 + [None, None, "15", None, None]


@pytest.fixture(scope="module")
def fitted():
    from hike2vec import epa, winprob
    model, ep_model = winprob.load(), epa.load_model()
    if model is None or ep_model is None:
        pytest.skip("no trained win probability model")
    return model, ep_model


def _game(rows, home_pts=24, away_pts=17):
    """A made-up game from short row specs: KC (id 1) at home against DEN (id 2). Each row gives off, q, clock, down,
    togo, yl100, kind, text, and the running score (hs, as) after it; P.Mahomes (id 15) is KC's passer."""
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
    a = swings.grade(*_game(DRIVE + [KICK] + AFTER_KICK), model=model, ep_model=ep_model)[0]
    b = swings.grade(*_game(DRIVE + [ONSIDE] + AFTER_ONSIDE), model=model, ep_model=ep_model)[0]
    td_a, td_b = a.set_index("i").loc[1], b.set_index("i").loc[1]
    assert td_a["after_kind"] == td_b["after_kind"] == "kickoff"
    # the onside recovery isn't the quarterback's (both games' average kickoff start is the 25: one touchback, and
    # onside kicks don't count toward the average)
    assert td_a["wp_after"] == pytest.approx(td_b["wp_after"])
    assert td_a["wp_after"] > td_a["wp"]


def test_timeouts_after_the_whistle_and_overtime_coin_flips_dont_count(fitted):
    model, ep_model = fitted
    plays = [_row("1", 4, 30, 1, 10, 40, "pass", "P.Mahomes pass short right to T.Kelce for 5 yards.", 14, 14),
             _row("1", 4, 25, 2, 5, 35, "pass", "P.Mahomes pass incomplete deep left to X.Worthy.", 14, 14),
             _row("2", 5, 600, 1, 10, 75, "rush", "J.Williams up the middle to DEN 30 for 5 yards.", 14, 14)]
    timeout = _row("1", 4, 25, -1, 0, 0, "other", "Timeout #1 by DEN at 00:25.", 14, 14)
    a = swings.grade(*_game(plays, 20, 14), model=model, ep_model=ep_model)[0]
    b = swings.grade(*_game(plays[:1] + [timeout] + plays[1:], 20, 14), model=model, ep_model=ep_model)[0]
    assert a["wp_after"].iloc[0] == pytest.approx(b["wp_after"].iloc[0])
    assert b["after_kind"].iloc[1] == "period_end"


def test_fourth_down_plays_are_measured_from_going_for_it(fitted):
    model, ep_model = fitted
    plays = [_row("1", 3, 400, 3, 6, 50, "pass", "P.Mahomes pass short right to T.Kelce for 5 yards.", 10, 10),
             _row("1", 3, 360, 4, 1, 45, "pass", "P.Mahomes pass short right to T.Kelce for 2 yards.", 10, 10),
             _row("1", 3, 330, 1, 10, 43, "pass", "P.Mahomes pass incomplete short left to X.Worthy.", 10, 10),
             _row("2", 4, 100, 1, 10, 75, "rush", "J.Williams up the middle to DEN 30 for 5 yards.", 10, 17)]
    P, G = _game(plays, 10, 17)
    P = P.assign(target_id=None, pen_player=None, pen_player_id=None, pen_team=None, pen_status=None, **{"def": np.where(P["off"] == "1", "2", "1")})
    out = wpa.scrimmage(swings.grade(P, G, model, ep_model)[0], P, G).set_index("i")
    assert out["wp_go"].isna().tolist() == [True, False, True, True]
    sneak = out.loc[1]
    assert sneak["d"] == pytest.approx(sneak["wp_after"] - sneak["wp_go"])
    assert sneak["wp_go"] > sneak["wp"]                     # 4th and 1 near midfield: going is worth more than average
    assert 0 < sneak["d"] < sneak["wp_after"] - sneak["wp"]


def test_two_even_teams_are_even(fitted):
    """A tie game's first snap from the same spot is the same for both teams, and the two add up to about one."""
    model, ep_model = fitted
    row = lambda off: _row(off, 1, 900, 1, 10, 75, "rush", "J.Williams up the middle for 3 yards.", 0, 0)      # noqa: E731
    end = _row("1", 4, 10, 1, 10, 50, "rush", "J.Williams up the middle for 3 yards.", 7, 0)
    a, b = (swings.grade(*_game([row(o), end]), model=model, ep_model=ep_model)[0]["wp"].iloc[0] for o in ("1", "2"))
    assert a == pytest.approx(b) and 0.45 < a < 0.6


def test_kickoffs_are_measured_from_the_average_start(fitted):
    model, ep_model = fitted
    long = _row("1", 2, 555, 0, 0, 65, "special", "H.Butker kicks 60 yards from KC 35 to DEN 5. M.Mims to KC 20 for 75 yards.", 14, 7)
    near = [_row("2", 2, 545, 1, 10, 20, "rush", "J.Williams up the middle for 3 yards.", 14, 7), AFTER_KICK[1]]
    end = _row("1", 4, 10, 1, 10, 50, "rush", "I.Pacheco up the middle for 3 yards.", 14, 7)
    K = swings.grade(*_game(DRIVE + [KICK] + AFTER_KICK + [end]), model=model, ep_model=ep_model)[1]
    assert K["recv"].tolist() == ["2"] and abs(K["d"].iloc[0]) < 0.02      # the season's only kick is its average
    # a second game where the return went to the 20: the average start is now halfway between the two
    (P, G), (P2, G2) = _game(DRIVE + [KICK] + AFTER_KICK + [end]), _game(DRIVE + [long] + near + [end])
    P, G = pd.concat([P, P2.assign(event_id="8")]), pd.concat([G, G2.assign(event_id="8")])
    K = swings.grade(P, G, model, ep_model)[1].set_index("event_id")["d"]
    assert K["8"] > 0.02 and K["9"] < -0.02


# ------------------------------------------------------------------ credit
def _season(games=40, seed=0):
    """A made-up season for two units, graded already: four teams, one quarterback, one receiver, and two linemen on
    offense, and two defenders a side. Team A's quarterback is good."""
    rng = np.random.default_rng(seed)
    U, S = [], []
    for g in range(games):
        a, b = rng.choice(list("ABCD"), 2, replace=False)
        for off, de in ((a, b), (b, a)):
            n = 60.0
            x = rng.normal(0.15 * (off == "A") * n, 25)
            U.append((f"g{g}", off, de, x, n))
            S += [(f"g{g}", off, "off", f"{off}q", "QB", 1.0, n, 0.5 * x), (f"g{g}", off, "off", f"{off}w", "WR", 1.0, n, 0.2 * x)]
            S += [(f"g{g}", off, "off", f"{off}l{k}", "OL", 1.0, n, 0.15 * x) for k in (1, 2)]
            S += [(f"g{g}", de, "def", f"{de}d{k}", "DB", 1.0, n, -0.5 * x) for k in (1, 2)]
    return (pd.DataFrame(S, columns=["event_id", "team_id", "side", "athlete_id", "grp", "sn", "n", "x"]),
            pd.DataFrame(U, columns=["event_id", "off", "def", "x", "n"]))


def test_rates_compare_with_the_position_and_pull_small_samples_in():
    S, U = _season()
    b = wpa.rates(S, U)
    q = b.loc["off"].loc[["Aq", "Bq", "Cq", "Dq"]]
    assert (q["raw"] * q["n"]).sum() == pytest.approx(0)            # the average quarterback is at zero
    assert q["r"].idxmax() == "Aq" and 0 < q.loc["Aq", "r"] < q.loc["Aq", "raw"]
    few = wpa.rates(S[S["event_id"].isin(["g0", "g1", "g2"])], U[U["event_id"].isin(["g0", "g1", "g2"])])
    kept = lambda d: (d["r"].abs() / d["raw"].abs()).loc["off"].filter(like="q").median()      # noqa: E731
    assert kept(few) < 0.5 * kept(b)                                # three games say much less than forty


def test_strengths_find_the_good_offense_and_its_schedule():
    S, U = _season(200)
    o, d = wpa.strengths(U)
    assert o.idxmax() == "A" and o["A"] > 0.05
    assert abs(o.mean()) < 0.05 and abs(d.mean()) < 0.05


def test_named_shares_never_add_up_to_more_than_the_play():
    Q = pd.DataFrame({"event_id": "9", "i": range(5), "unit": True, "no_play": [False, False, True, False, False],
                      "kind": ["pass", "rush", "penalty", "pass", "rush"], "job": ["sack", None, None, "scramble", "qb_run"],
                      "qb_id": ["15", None, None, "15", "15"], "rusher_id": [None, "22", None, None, "15"], "target_id": None,
                      "sack": [True, False, False, False, False], "pen_status": [None, None, "accepted", None, None],
                      "pen_team": [None, None, "2", None, None], "pen_player_id": [None, None, "77", None, None], "off": "1", "def": "2"})
    credits = pd.DataFrame({"event_id": "9", "i": [0, 0, 1, 1], "athlete_id": ["90", "90", "50", "51"], "share": [1.0, 1.0, 0.5, 0.5],
                            "role": ["sack", "ff", "tkl", "tkl"], "made": [True, True, True, False]})
    from unittest import mock
    with mock.patch.object(wpa.defenders, "credits", return_value=credits):
        C = wpa.named(Q, None, pd.DataFrame()).set_index(["i", "side", "athlete_id", "job"])["share"]
    assert C[(0, "off", "15", "sack")] == wpa.SHARES["sack"] and C[(1, "off", "22", "rush")] == wpa.SHARES["rush"]
    # he keeps the ball on a sack, a scramble, and a run, so his share is the same, and a run isn't also a handoff
    assert C[3].to_dict() == {("off", "15", "scramble"): wpa.SHARES["sack"]} and C[4].to_dict() == {("off", "15", "qb_run"): wpa.SHARES["sack"]}
    assert C[0].loc["def"].sum() == pytest.approx(1.0)              # a strip sack: 1 + 1/2, scaled to the whole play
    assert C[(1, "def", "50", "d_stop")] == wpa.SHARES["d_stop"] / 2 and (1, "def", "51", "d_stop") not in C.index
    assert C[(2, "def", "77", "flag")] == wpa.SHARES["flag"]


def test_the_player_is_found_by_the_name_in_the_text():
    who = wpa.names(pd.DataFrame({"event_id": "9", "team_id": ["1", "1", "2"], "athlete_id": ["7", "8", "9"],
                                  "name": ["Harrison Butker", "Matt Araiza", "Marvin Mims Jr."]}),
                    pd.DataFrame(columns=["event_id", "team_id", "athlete_id", "name"]))
    kicks = pd.DataFrame({"event_id": "9", "i": range(4), "off": "1", "recv": "2", "text": [
        "(3:12) H.Butker 38 yard field goal is GOOD, Center-J.Winchester, Holder-M.Araiza.", "Harrison Butker 52 Yd Field Goal",
        "(9:58) M.Araiza punts 51 yards to DEN 14, Center-J.Winchester. M.Mims to DEN 25 for 11 yards (J.Watson).",
        "(Kick formation) PENALTY on KC, Delay of Game, 5 yards."]})
    assert wpa.find(kicks, "off", wpa.RE_KICKER["fg"], who, "fg")["athlete_id"].tolist() == ["7", "7"]
    assert wpa.find(kicks, "off", wpa.RE_KICKER["punt"], who, "punt")[["i", "athlete_id"]].values.tolist() == [[2, "8"]]
    assert wpa.find(kicks, "recv", wpa.RE_RETURN, who, "punt_return")[["i", "athlete_id"]].values.tolist() == [[2, "9"]]


def _real_game(fitted):
    """A made-up game with a box score and snap counts, all the way through ``player_games``."""
    fg = _row("1", 3, 400, 4, 8, 30, "special", "H.Butker 48 yard field goal is GOOD, Center-J.Winchester, Holder-M.Araiza.", 17, 7)
    punt = _row("2", 3, 200, 4, 9, 70, "special", "J.Bailey punts 50 yards to KC 20, Center-M.Fraboni. X.Worthy to KC 31 for 11 yards "
                "(J.Skinner).", 17, 7)
    end = _row("1", 4, 10, 1, 10, 50, "rush", "I.Pacheco up the middle to KC 48 for -2 yards (N.Bonitto).", 17, 7)
    P, G = _game(DRIVE + [KICK] + AFTER_KICK + [fg, punt, end], 17, 7)
    n = len(P)
    P["target_id"] = pd.array(["87", "1"] + [None] * (n - 2), dtype="string")
    P["rusher_id"] = pd.array([None] * 3 + ["33", "33"] + [None] * (n - 6) + ["22"], dtype="string")
    P["def"] = np.where(P["off"] == "1", "2", "1")
    P["pts_off"] = [0.0, 6.0, 0, 0, 0, 3.0, 0, 0]
    P = P.assign(pen_player=None, pen_player_id=None, pen_team=None, pen_status=None, interception=False, success=0.0, yds=0.0, epa=0.0)
    G = G.assign(season=2026, date="2026-12-20T18:00Z")
    one = [("1", "15", "Patrick Mahomes", "QB"), ("1", "87", "Travis Kelce", "TE"), ("1", "1", "Xavier Worthy", "WR"), ("1", "22", "Isiah Pacheco", "RB"),
           ("1", "62", "Creed Humphrey", "OL"), ("1", "65", "Trey Smith", "OL"), ("2", "52", "Nik Bonitto", "LB"), ("2", "2", "Pat Surtain", "DB")]
    two = [("2", "33", "Javonte Williams", "RB"), ("2", "72", "Garett Bolles", "OL"), ("1", "95", "Chris Jones", "DL")]
    kick = [("1", "7", "Harrison Butker", "K"), ("2", "8", "Jake Bailey", "P"), ("2", "40", "JL Skinner", "DB")]
    s = pd.DataFrame(one + two + kick, columns=["team_id", "athlete_id", "name", "grp"]).assign(event_id="9", snaps=10, off=0.0, st=0.0)
    s["spot"] = s["athlete_id"].map({"62": "C", "65": "G", "72": "T", "52": "edge", "95": "inside"}).fillna("")
    s["def"] = s["grp"].isin(["LB", "DB", "DL"]).astype(float)
    s["off"] = s["grp"].isin(["QB", "TE", "WR", "RB", "OL"]).astype(float)
    s.loc[s["athlete_id"].isin(["40", "22", "8", "7", "65"]), "st"] = 0.5
    s.loc[s["athlete_id"] == "40", "def"] = 0.0
    return P, G, s


def test_a_units_change_is_split_among_everybody_on_the_field(fitted):
    P, G, s = _real_game(fitted)
    box = s[["event_id", "team_id", "athlete_id", "name"]].assign(season=2026)
    S, U = wpa.player_games(P, G, box, s, *fitted)
    o, d = wpa.strengths(U)
    for u in U.itertuples():
        off = S[(S["side"] == "off") & (S["team_id"] == u.off)]
        assert off["x"].sum() == pytest.approx(u.x - d[u._3] * u.n)        # every bit of the change goes to somebody
        de = S[(S["side"] == "def") & (S["team_id"] == u._3)]
        assert de["x"].sum() == pytest.approx(-u.x + o[u.off] * u.n)
    x = S.groupby(["athlete_id", "side"])["x"].sum()
    assert x[("62", "off")] == pytest.approx(x[("65", "off")])             # two linemen with the same snaps
    st = S[S["side"] == "st"].groupby(["athlete_id", "grp"])["x"].sum()
    assert st[("7", "fg")] > 0 and ("8", "punt") in st.index and ("1", "punt_return") in st.index and ("40", "cover") in st.index


def test_a_sack_counts_against_the_linemen_who_block_that_spot():
    line = [("l1", "T"), ("l2", "G"), ("l3", "C"), ("l4", "G"), ("l5", "T")]
    snaps = pd.DataFrame([("9", "1", a, "OL", p, 1.0) for a, p in line] + [("9", "2", "e", "LB", "edge", 0.0), ("9", "2", "i", "DL", "inside", 0.0),
                          ("9", "2", "b", "DB", "", 0.0)], columns=["event_id", "team_id", "athlete_id", "grp", "spot", "off"])
    Q = pd.DataFrame({"event_id": "9", "i": range(4), "unit": True, "kind": ["pass", "pass", "pass", "rush"], "no_play": False, "off": "1"})
    beat = lambda who: wpa.beaten(Q, pd.DataFrame({"event_id": "9", "i": 0, "athlete_id": who, "job": "d_sack", "share": 1 / len(who)}),      # noqa: E731
                                  snaps).set_index("athlete_id")
    edge, inside, blitz = beat(["e"]), beat(["i"]), beat(["b"])
    assert edge.loc["l1", "beat"] == edge.loc["l5", "beat"] > 0 > edge.loc["l2", "beat"]
    assert inside.loc["l3", "beat"] > 0 > inside.loc["l1", "beat"]
    for d in (edge, inside, blitz, beat(["e", "i"])):
        assert d["beat"].sum() == pytest.approx(0) and (d["db"] == 3).all()       # it only moves blame between linemates
    assert blitz["beat"].abs().max() == 0


def test_a_lineman_is_compared_with_his_own_spot_and_beaten_ones_lose_credit():
    S = pd.DataFrame({"side": "off", "grp": "OL", "athlete_id": ["a", "b", "c", "d"], "spot": ["T", "T", "G", "G"], "n": 1000.0,
                      "db": 600.0, "beat": [6.0, 2.0, -3.0, -3.0]})
    p = wpa.protection(S)
    assert p["a"] < 0 < p["b"] and p["a"] == pytest.approx(-p["b"]) and p[["c", "d"]].abs().max() == 0
    assert p["a"] == pytest.approx(-wpa.SACK * 2 / (600 + wpa.SACK_PAD) * 0.6)


def test_a_flagged_lineman_is_found_by_name_and_answers_for_all_of_it(fitted):
    P, G, s = _real_game(fitted)
    flag = P.iloc[[0]].assign(kind="penalty", no_play=True, passer_id=None, target_id=None, pen_player="C.Humphrey", pen_team="1", pen_status="accepted",
                              text="PENALTY on KC-C.Humphrey, False Start, 5 yards, enforced at DEN 20 - No Play.")
    P = pd.concat([P.iloc[:1], flag, P.iloc[1:]], ignore_index=True)
    P["i"] = np.arange(len(P))
    box = s[["event_id", "team_id", "athlete_id", "name"]].assign(season=2026)
    got = lambda: wpa.player_games(P, G, box, s, *fitted)[0].query("side == 'off'").set_index("athlete_id")["x"]      # noqa: E731
    full = got()
    with pytest.MonkeyPatch.context() as m:
        m.setitem(wpa.SHARES, "ol_flag", 0.0)
        even = got()
    lost = full["62"] - even["62"]
    assert lost != 0 and full["65"] - even["65"] == pytest.approx(-lost)      # what the other lineman no longer shares
    assert full.sum() == pytest.approx(even.sum())


def test_past_seasons_come_from_history_until_the_rules_change(tmp_path, monkeypatch):
    monkeypatch.setattr(wpa, "HIST_FILE", tmp_path / "wpa.parquet")
    monkeypatch.setattr(wpa, "current_season", lambda: 2026)
    monkeypatch.setattr(wpa, "fingerprint", lambda: "one")
    monkeypatch.setattr(wpa, "snap_counts", lambda s, G: s)
    ran = []

    def season_table(P, games, box, snaps, **kw):
        ran.append(snaps)
        return pd.DataFrame([["7", "1", "A B", "QB", 17, 1000, 1.23456, 1, 60, 0.2]], columns=wpa.COLS)
    monkeypatch.setattr(wpa, "season_table", season_table)
    P = pd.DataFrame({"season": [2012, 2024, 2025, 2026], "event_id": list("abcd"), "kind": "pass", "passer_id": "7"})
    box = pd.DataFrame({"season": [2024]})
    t = wpa.table(P, None, box)
    assert ran == [2024, 2025, 2026] and sorted(t["season"]) == ran and t["wpa"].tolist() == [1.2346] * 3
    assert sorted(pd.read_parquet(tmp_path / "wpa.parquet")["season"]) == [2024, 2025]      # this season isn't stored
    ran.clear()
    assert sorted(wpa.table(P, None, box)["season"]) == [2024, 2025, 2026] and ran == [2026]
    monkeypatch.setattr(wpa, "fingerprint", lambda: "two")
    ran.clear()
    assert len(wpa.table(P, None, box)) == 3 and ran == [2024, 2025, 2026]


def test_a_game_without_snap_counts_borrows_the_last_one(tmp_path, monkeypatch):
    from hike2vec import roster
    counts = pd.DataFrame({"pfr_game_id": "202609130kan", "season": 2026, "team": ["KC", "KC", "DEN"], "opponent": ["DEN", "DEN", "KC"], "player": ["A B", "C D", "E F"],
                           "pfr_player_id": ["a", "c", "e"], "position": ["QB", "G/T", "CB"], "offense_snaps": [60.0, 60, 0],
                           "offense_pct": [1.0, 1.0, 0], "defense_snaps": [0.0, 0, 55], "defense_pct": [0, 0, 1.0],
                           "st_snaps": [0.0, 4, 2], "st_pct": [0, 0.2, 0.1]})
    counts.to_parquet(tmp_path / "s.parquet")
    pd.DataFrame({"pfr_id": ["a", "e"], "espn_id": ["15", "2"], "position": ["QB", "CB"], "pff_position": ["QB", "CB"]}).to_parquet(tmp_path / "p.parquet")
    monkeypatch.setattr(roster, "_file", lambda tag, name, fresh: str(tmp_path / ("p.parquet" if tag == "players" else "s.parquet")))
    G = pd.DataFrame({"event_id": ["1", "2"], "season": 2026, "date": ["2026-09-14T00:20Z", "2026-09-20T17:00Z"], "home_id": ["12", "12"],
                      "away_id": ["7", "7"], "home_abbr": "KC", "away_abbr": "DEN"})
    s = wpa.snap_counts(2026, G)
    assert len(s) == 6 and s[s["event_id"] == "2"]["athlete_id"].tolist() == ["15", "pfr:c", "2"]
    assert s["grp"].tolist()[:3] == ["QB", "OL", "DB"] and s["snaps"].tolist()[:3] == [60, 64, 57]


def test_a_game_with_the_teams_the_wrong_way_round_is_turned_back(tmp_path, monkeypatch):
    from hike2vec import roster
    d = pd.DataFrame([(f"2026{day}0kan", t, o, f"{t}{i}") for day in ("0913", "0920", "0927") for t, o in (("KC", "DEN"), ("DEN", "KC"))
                      for i in range(3)], columns=["pfr_game_id", "team", "opponent", "pfr_player_id"])
    last = d["pfr_game_id"] == "202609270kan"
    d.loc[last, ["team", "opponent"]] = d.loc[last, ["opponent", "team"]].to_numpy()
    d.assign(player=d["pfr_player_id"], position="QB", offense_snaps=60.0, offense_pct=1.0, defense_snaps=0.0, defense_pct=0.0, st_snaps=0.0,
             st_pct=0.0).to_parquet(tmp_path / "s.parquet")
    pd.DataFrame({"pfr_id": ["x"], "espn_id": ["1"], "position": "QB", "pff_position": "QB"}).to_parquet(tmp_path / "p.parquet")
    monkeypatch.setattr(roster, "_file", lambda tag, name, fresh: str(tmp_path / ("p.parquet" if tag == "players" else "s.parquet")))
    G = pd.DataFrame({"event_id": ["1", "2", "3"], "season": 2026, "date": [f"2026-09-{x}T17:00Z" for x in (13, 20, 27)], "home_id": "12",
                      "away_id": "7", "home_abbr": "KC", "away_abbr": "DEN"})
    s = wpa.snap_counts(2026, G)
    assert len(s) == 18 and (s["team_id"] == np.where(s["name"].str.startswith("KC"), "12", "7")).all()


def test_the_postseasons_part_of_a_season(monkeypatch):
    S, U = _season(40)
    late = {f"g{i}" for i in range(36, 40)}
    b, all_, none = wpa.rates(S, U, late), wpa.rates(S, U, set(S["event_id"])), wpa.rates(S, U)
    assert b["r"].to_numpy() == pytest.approx(none["r"].to_numpy()) and none["post"].abs().max() == 0      # the season's rate doesn't move
    assert all_["post"].to_numpy() == pytest.approx((all_["r"] * all_["n"]).to_numpy())     # every game in it: the whole season
    early = wpa.rates(S, U, set(S["event_id"]) - late)
    assert (b["post"] + early["post"]).to_numpy() == pytest.approx((b["r"] * b["n"]).to_numpy())           # and the parts add up


def test_a_player_missing_from_the_id_table_is_found_in_the_box_score():
    s = pd.DataFrame({"team_id": ["25", "25", "24"], "athlete_id": ["pfr:PineEd00", "pfr:LongSn00", "7"],
                      "name": ["Eddy Pineiro", "Long Snapper", "A B"]})
    box = pd.DataFrame({"team_id": ["25", "24"], "name": ["Eddy Piñeiro", "A B"], "athlete_id": ["4034949", "7"]})
    assert wpa.box_ids(s, box)["athlete_id"].tolist() == ["4034949", "pfr:LongSn00", "7"]


def test_a_warning_when_the_text_stops_naming_defenders(capsys):
    box = pd.DataFrame({"sacks": [2.0, 1.0], "pd": [6.0, 4.0]})
    C = pd.DataFrame({"role": ["sack", "sack", "sack", "sack", "pd", "int"], "share": [1, 1, 0.5, 0.5, 1, 1]})
    assert wpa.check_text(C, box) == {"sacks": 1.0, "pd": 0.2}
    out = capsys.readouterr().out
    assert "only 20% of the box score's pd" in out and "sacks" not in out
    assert wpa.check_text(C, pd.DataFrame()) == {}
