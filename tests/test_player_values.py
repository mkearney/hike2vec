"""Player EPA: the opponent comes out of every play, college levels keep their own averages, and incompletions with no
receiver in the text are shared out among the ones who were thrown to."""
import pandas as pd
import pytest

from hike2vec import players


def play(event_id, off, dfn, kind="pass", epa=0.0, passer=None, rusher=None, target=None, complete=False, interception=False, season=2022):
    return {"event_id": event_id, "season": season, "off": off, "def": dfn, "kind": kind, "epa": epa, "success": float(epa > 0), "passer_id": passer,
            "rusher_id": rusher, "target_id": target, "complete": complete, "interception": interception, "sack": False, "kneel": False, "spike": False,
            "no_play": False}


def by_player(P, role, **kw):
    r = players.role_epa(P, **kw)
    return r[r["role"] == role].set_index("athlete_id")


def test_an_easy_schedule_earns_nothing():
    # two passers with the same EPA: one faced a defense that gives up 0.2 a dropback, the other an average one
    P = pd.DataFrame([play("1", "1", "3", epa=0.2, passer="easy")] * 50 + [play("2", "2", "4", epa=0.2, passer="hard")] * 50)
    D = pd.DataFrame({"season": 2022, "team": ["3", "4"], "pass_d": [0.2, 0.0], "rush_d": [0.0, 0.0]})
    raw, adj = by_player(P, "db"), by_player(P, "db", defense=D)
    assert raw.at["easy", "epa_rel"] == raw.at["hard", "epa_rel"] == pytest.approx(0.0)
    assert adj.at["hard", "epa_rel"] - adj.at["easy", "epa_rel"] == pytest.approx(0.2 * 50)
    assert adj["epa_rel"].sum() == pytest.approx(0.0) and adj.at["easy", "epa"] == pytest.approx(10.0)       # the raw total stays


def test_college_levels_have_their_own_average():
    P = pd.DataFrame([play("1", "1", "2", "rush", 0.3, rusher="fbs")] * 20 + [play("2", "3", "4", "rush", -0.1, rusher="fcs")] * 20)
    members = {2022: {"1": {"level": "FBS"}, "2": {"level": "FBS"}, "3": {"level": "FCS"}, "4": {"level": "FCS"}}}
    apart, together = by_player(P, "rush", members=members), by_player(P, "rush")
    assert apart["epa_rel"].abs().max() == pytest.approx(0.0, abs=1e-9) and together.at["fbs", "epa_rel"] == pytest.approx(4.0)


def test_incompletions_with_no_receiver_are_shared_out(monkeypatch):
    monkeypatch.setattr(players, "COLLEGE", True)
    game = ([play("1", "1", "2", epa=1.0, passer="q", target="a", complete=True)] * 6 + [play("1", "1", "2", epa=1.0, passer="q", target="b", complete=True)] * 2
            + [play("1", "1", "2", epa=-0.5, passer="q")] * 10)
    t = by_player(pd.DataFrame(game), "tgt")
    lost = 10 - players.THROWAWAYS * 10                                      # a few really were thrown away
    assert t.at["a", "n"] == pytest.approx(6 + lost * 0.75) and t.at["b", "n"] == pytest.approx(2 + lost * 0.25)
    assert t.at["a", "epa"] == pytest.approx(6 - 0.5 * lost * 0.75)
    late = by_player(pd.DataFrame(game).assign(season=players.TARGETS_NAMED), "tgt")
    assert late["n"].tolist() == [6, 2]                                     # the text names them now, so nothing is shared out
    monkeypatch.setattr(players, "COLLEGE", False)
    assert by_player(pd.DataFrame(game), "tgt")["n"].tolist() == [6, 2]


def test_small_samples_start_just_below_average():
    for role, (k, start) in players.ROLE.items():
        assert k > 0 and -0.1 < start <= 0 and players.BACKUP[role] <= 0
    assert players.value_impact(0, 0.0, 1, "db")[0] > players.BACKUP["db"]    # and above a typical backup passer
