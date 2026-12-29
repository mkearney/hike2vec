"""Model cards (hike2vec/model_cards.py): versions follow the change logs, every card has the five sections, numbers
come from the stored backtests, and the settings the cards quote match the code."""
import json
import re

import pytest

from hike2vec import model_cards as MC

SEMVER = re.compile(r"^\d+\.\d+\.\d+$")
FIELDS = ("name", "purpose", "method", "inputs", "limits")
CAPTIONS = {"Probability", "Classification", "Regression", "Ranking", "Betting", "Year to year"}


def tiles(card):
    return {t["k"]: t["v"] for g in card["perf"].get("groups") or [] for t in g["tiles"]}


def test_versions_follow_the_change_log():
    card = {"id": "x", "changes": [("new", "2026-01-01", ("nfl", "cfb"), "a"), ("minor", "2026-01-02", ("nfl",), "b"),
                                   ("patch", "2026-01-03", ("nfl", "cfb"), "c"), ("major", "2026-01-04", ("cfb",), "d")]}
    assert [h["v"] for h in MC.history(card, "nfl")] == ["1.0.0", "1.1.0", "1.1.1"]
    assert [h["v"] for h in MC.history(card, "cfb")] == ["1.0.0", "1.0.1", "2.0.0"]
    with pytest.raises(ValueError):
        MC.history({"id": "y", "changes": [("patch", "2026-01-01", ("nfl",), "no first release")]}, "nfl")


def test_change_logs_are_in_date_order_and_start_with_a_release():
    for card in MC.CARDS:
        for lg in card["leagues"]:
            h = MC.history(card, lg)
            assert h and h[0]["v"] == "1.0.0", (card["id"], lg)
            assert [x["date"] for x in h] == sorted(x["date"] for x in h), (card["id"], lg)


@pytest.mark.parametrize("lg", MC.LEAGUES)
def test_every_card_is_complete(lg):
    b = MC.build(lg)
    assert b["versioning"] and b["testing"] and b["groups"]
    assert len({m["id"] for m in b["models"]}) == len(b["models"])
    for m in b["models"]:
        for f in FIELDS:
            assert isinstance(m[f], str) and len(m[f]) >= (3 if f == "name" else 10), (lg, m["id"], f)
            assert "—" not in m[f], (lg, m["id"], f)   # no em dashes in site copy
        assert SEMVER.match(m["version"]) and m["changelog"][0]["v"] == m["version"]
        p = m["perf"]
        assert p["kind"] in ("oos", "partial", "insample", "none"), (lg, m["id"])
        for g in p.get("groups") or []:
            assert g["g"] in CAPTIONS and g["tiles"], (lg, m["id"], g["g"])
        if p["kind"] == "none":   # no results to show, so no tiles or test description
            assert not p.get("groups") and not p.get("eval"), (lg, m["id"])
        else:                     # results always say how, when, and on what they were tested
            assert p.get("groups") and p["eval"]["method"] and p["eval"]["period"], (lg, m["id"])
        if p["kind"] == "oos":
            assert p["eval"]["n"], (lg, m["id"])
        for r in (p.get("bench") or {}).get("rows") or []:
            assert r["k"] and r["v"], (lg, m["id"])
        assert m["trained"]["cadence"]


@pytest.mark.parametrize("lg", MC.LEAGUES)
def test_game_results_are_the_stored_backtest(lg):
    bt = json.loads((MC.ROOT / "artifacts" / lg / "backtest.json").read_text())["subsets"]["all"]
    cards = {m["id"]: m for m in MC.build(lg)["models"]}
    for cid, key in (("blend", "blend"), ("network", "net"), ("linear", "linear"), ("kalman", "kalman"),
                     ("adjusted", "points"), ("elo", "elo")):
        assert tiles(cards[cid])["Log loss"] == f"{bt[key]['log_loss']:.4f}"
        assert cards[cid]["perf"]["eval"]["n"] == f"{bt[key]['n']:,} games"


def test_stale_results_name_the_newer_version(tmp_path, monkeypatch):
    for c in MC.CARDS:      # the change logs as of December 22, so a later entry doesn't rewrite this test
        monkeypatch.setitem(c, "changes", [x for x in c["changes"] if x[1] < "2026-12-23"])
    monkeypatch.setattr(MC, "CARDS", [c for c in MC.CARDS if c["changes"]])      # without the models released since
    a = tmp_path / "artifacts" / "nfl"
    a.mkdir(parents=True)
    (a / "backtest.json").write_text(json.dumps({"seasons": [2012, 2025], "subsets": {"all": {
        k: {"n": 10, "log_loss": 0.6, "brier": 0.2, "accuracy": 0.6, "rmse": 13.0} for k in ("blend", "net", "linear")}}}))
    (a / "ablation.json").write_text(json.dumps({"qb": {"n": 10, "with": 0.6, "without": 0.61, "lo": 0.0, "hi": 0.02}}))
    (a / "runs.json").write_text(json.dumps({"game_backtest": "2026-11-26"}))
    b = {m["id"]: m for m in MC.build("nfl", tmp_path)["models"]}
    # the newest change wins, here an input's: expected points changed after the backtest (2026-12-08). A card's own
    # change on the same day wins the tie, and names no other model: the margin rating and the linear model that uses
    # it both changed on 2026-12-22
    assert b["qb"]["perf"]["stale"] == {"name": "Expected points (EPA)", "v": "1.0.1", "date": "2026-12-08"}
    assert b["linear"]["perf"]["stale"] == {"name": None, "v": "1.3.0", "date": "2026-12-22"}
    assert b["blend"]["perf"]["stale"] == {"name": "Linear game model", "v": "1.3.0", "date": "2026-12-22"}
    (a / "runs.json").write_text(json.dumps({"game_backtest": "2026-12-08"}))
    b = {m["id"]: m for m in MC.build("nfl", tmp_path)["models"]}
    assert "stale" not in b["qb"]["perf"] and b["linear"]["perf"]["stale"]["date"] == "2026-12-22"
    (a / "runs.json").write_text(json.dumps({"game_backtest": "2026-12-22"}))
    b = {m["id"]: m for m in MC.build("nfl", tmp_path)["models"]}
    assert "stale" not in b["linear"]["perf"] and "stale" not in b["blend"]["perf"]


def test_stamp_writes_runs(tmp_path, monkeypatch):
    import datetime as dt

    from hike2vec import config
    monkeypatch.setattr(config, "ARTIFACTS", tmp_path)
    MC.stamp("ep", when=dt.date(2026, 12, 2))
    MC.stamp("game_models", "game_backtest", when=dt.date(2026, 12, 2))
    assert json.loads((tmp_path / "runs.json").read_text()) == {"ep": "2026-12-02", "game_backtest": "2026-12-02",
                                                                "game_models": "2026-12-02"}


def test_quoted_settings_match_the_code():
    from hike2vec import config, fourth, players, qb, ratings
    if config.COLLEGE:
        pytest.skip("the NFL settings are checked in an NFL process")
    cards = {m["id"]: m for m in MC.build("nfl")["models"]}
    assert f"K {ratings.ELO_K:g}, home edge {ratings.ELO_HFA:g} Elo points" in cards["elo"]["method"]
    k = ratings.KAL
    assert f"weekly drift {k['week_sd']:g} points, {round(100 * k['carry'])} percent carried" in cards["kalman"]["method"]
    assert f"home edge {k['hfa']:.1f}" in cards["kalman"]["method"]
    q = cards["qb"]["method"]
    assert f"worth {qb.K_SHRINK:g} plays" in q
    assert f"Questionable starts {round(100 * qb.P_START_QUESTIONABLE)} percent" in q
    assert f"with that listing, {round(100 * qb.P_RETURN_QUESTIONABLE)} percent" in q
    a, b, c = ([round(100 * p) for p in qb.P_PRACTICE[k]] for k in ("full", "limited", "none"))
    assert f"{a[0]} and {a[1]} percent after a full practice, {b[0]} and {b[1]} after a limited one, {c[0]} and {c[1]} after none" in q
    assert fourth.SEASONS == 5 and "last five seasons" in cards["fourth"]["method"]
    assert f"under {100 * fourth.TOSS_UP:g} points is a toss-up" in cards["fourth"]["method"]
    assert qb.W_QBR == 0.5 and "Half EPA per play" in q
    assert round(100 * qb.DECAY) == 60 and "60 percent" in q
    for lg, r in players.ROLES.items():
        card = next(m for m in MC.build(lg)["models"] if m["id"] == "player_epa")
        assert f"{r['db'][0]:g} dropbacks, {r['rush'][0]:g} rushes, {r['tgt'][0]:g} targets" in card["method"]
    from hike2vec import wpa
    words = {1: "all of it", .5: "half", .25: "a quarter"}
    w, s = cards["wpa"]["method"], wpa.SHARES
    assert f"a passer {words[s['pass']]}, the receiver {words[s['target']]}, a runner {words[s['rush']]}" in w
    assert f"a sacker {words[s['d_sack']]}" in w
    assert f"since {wpa.FIRST_SEASON}" in cards["wpa"]["inputs"]


def test_quoted_college_settings_match_the_code():
    """The settings are picked when the code loads, so the college ones come from a college process."""
    import os
    import subprocess
    import sys
    ask = ("import json; from hike2vec import qb, ratings as r; print(json.dumps([r.ELO_K, r.ELO_HFA, r.ELO_REVERT, r.SEASON_ELO, r.KAL, "
           "qb.PRIOR, qb.K_SHRINK, qb.UNPROVEN, qb.BASELINE_GAMES, qb.BASE_DECAY]))")
    out = subprocess.run([sys.executable, "-c", ask], env={**os.environ, "HIKE2VEC_LEAGUE": "cfb"}, cwd=MC.ROOT, check=True,
                         capture_output=True, text=True).stdout
    k, home, revert, season, kal, prior, shrink, unproven, starts, decay = json.loads(out)
    cards = {m["id"]: m["method"] for m in MC.build("cfb")["models"]}
    assert f"K {k:g}, home edge {home:g} Elo points, {round(100 * (1 - revert))} percent carried" in cards["elo"]
    assert f"moves faster (K {season['k']:g}) and starts every season at the level's average" in cards["elo"] and season["revert"] == 1
    assert f"weekly drift {kal['week_sd']:g} points, and all of a rating carries over" in cards["kalman"] and kal["carry"] == 1
    assert "Home field isn't taken out" in cards["kalman"] and kal["hfa"] == 0
    assert f"a flat −{-prior:.2f} prior worth {shrink:g} plays" in cards["qb"] and f"a half after {unproven:g} plays" in cards["qb"]
    changes = " ".join(c[3] for c in next(m for m in MC.CARDS if m["id"] == "qb")["changes"])
    assert f"a plain average of the last {starts} starts" in changes and decay == 1


def test_site_build_writes_models_json(tmp_path):
    (tmp_path / "docs" / "cfb" / "data").mkdir(parents=True)
    MC.write_all(tmp_path)
    d = json.loads((tmp_path / "docs" / "cfb" / "data" / "models.json").read_text())
    assert d["league"] == "cfb" and {"cfp_selection", "power"} <= {m["id"] for m in d["models"]}
    assert not (tmp_path / "docs" / "nfl" / "data" / "models.json").exists()


@pytest.mark.parametrize("lg", MC.LEAGUES)
def test_edge_card_reads_the_stored_fit(lg):
    e = json.loads((MC.ROOT / "artifacts" / lg / "edge.json").read_text())
    cards = {m["id"]: m for m in MC.build(lg)["models"]}
    card = cards["edge"]
    assert f"b is {e['spread']['b']:.2f} for spreads" in card["method"]
    r = e["spread"]["replay"]
    assert tiles(card)["Bets won"] == f"{100 * r['bets']['win']:.1f}%"
    assert card["perf"]["eval"]["n"].endswith(f"{r['bets']['n']:,} spread bets")
    if "total" in e:
        assert f"{e['total']['n']:,} games" in cards["total"]["perf"]["bench"]["rows"][0]["x"]


def test_track_record_note_reads_track_json(tmp_path):
    (tmp_path / "artifacts" / "nfl").mkdir(parents=True)
    (tmp_path / "artifacts" / "nfl" / "backtest.json").write_text(json.dumps({"subsets": {"all": {
        "blend": {"n": 10, "log_loss": 0.6, "brier": 0.2, "accuracy": 0.6, "rmse": 13.0}}}}))
    (tmp_path / "docs" / "data").mkdir(parents=True)
    (tmp_path / "docs" / "data" / "track.json").write_text(json.dumps({"leagues": {"nfl": {
        "since": "2026-12-07T12:00:00Z", "summary": {"n": 1, "closer": 0.0, "miss_model": 23.8, "miss_line": 19.5}}}}))
    blend = next(m for m in MC.build("nfl", tmp_path)["models"] if m["id"] == "blend")
    live = blend["perf"]["live"][0]
    assert live.startswith("Since Dec 7, locked 48 hours before kickoff: closer to the final margin than the line 0%")
    assert live.endswith("Average miss 23.8 points, line 19.5 (1 game).")


@pytest.mark.parametrize("lg", MC.LEAGUES)
def test_power_card_names_the_reference_team(lg):
    power = next(m for m in MC.build(lg)["models"] if m["id"] == "power")
    ref = {"nfl": "NFL", "cfb": "FBS"}[lg]
    assert f"average {ref} team" in power["purpose"] and f"every {ref} team" in power["method"]
