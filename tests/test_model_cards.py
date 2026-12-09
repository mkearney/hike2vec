"""Model cards (hike2vec/model_cards.py): versions follow the change logs, every card is complete, numbers come from
the stored backtests, and the settings the cards quote match the code."""
import json
import re

import pytest

from hike2vec import model_cards as MC

SEMVER = re.compile(r"^\d+\.\d+\.\d+$")
FIELDS = ("name", "purpose", "approach", "data", "features", "limits")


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
        assert m["perf"]["kind"] in ("oos", "partial", "insample", "none")
        if m["perf"]["kind"] == "none":
            assert m["perf"]["text"]
        if m["perf"]["kind"] == "oos":
            assert m["eval"] and m["eval"]["method"] and m["eval"]["n"], (lg, m["id"])
        assert m["trained"]["cadence"]


@pytest.mark.parametrize("lg", MC.LEAGUES)
def test_game_results_are_the_stored_backtest(lg):
    bt = json.loads((MC.ROOT / "artifacts" / lg / "backtest.json").read_text())["subsets"]["all"]
    cards = {m["id"]: m for m in MC.build(lg)["models"]}
    for cid, key in (("blend", "blend"), ("network", "net"), ("linear", "linear"), ("kalman", "kalman"),
                     ("adjusted", "points"), ("elo", "elo")):
        tiles = {t["k"]: t["v"] for t in cards[cid]["perf"]["tiles"]}
        assert tiles["Log loss"] == f"{bt[key]['log_loss']:.4f}"
        assert cards[cid]["eval"]["n"] == f"{bt[key]['n']:,} games"


def test_stale_results_name_the_newer_version(tmp_path):
    a = tmp_path / "artifacts" / "nfl"
    a.mkdir(parents=True)
    (a / "backtest.json").write_text(json.dumps({"seasons": [2012, 2025], "subsets": {"all": {
        k: {"n": 10, "log_loss": 0.6, "brier": 0.2, "accuracy": 0.6, "rmse": 13.0} for k in ("blend", "net", "linear")}}}))
    (a / "ablation.json").write_text(json.dumps({"n": 10, "with_qb": 0.6, "without_qb": 0.61, "lo": 0.0, "hi": 0.02}))
    (a / "runs.json").write_text(json.dumps({"game_backtest": "2026-11-26"}))
    b = {m["id"]: m for m in MC.build("nfl", tmp_path)["models"]}
    # the newest change wins, here an input's: expected points changed after the backtest (2026-12-08). A card's own
    # change on the same day wins the tie, and names no other model
    ep = {"name": "Expected points (EPA)", "v": "1.0.1", "date": "2026-12-08"}
    assert b["qb"]["stale"] == ep
    assert b["linear"]["stale"] == {"name": None, "v": "1.2.1", "date": "2026-12-08"}
    assert b["blend"]["stale"] == {"name": None, "v": "1.1.0", "date": "2026-12-08"}
    (a / "runs.json").write_text(json.dumps({"game_backtest": "2026-12-07"}))
    b = {m["id"]: m for m in MC.build("nfl", tmp_path)["models"]}
    assert b["qb"]["stale"]["date"] == b["linear"]["stale"]["date"] == "2026-12-08"
    (a / "runs.json").write_text(json.dumps({"game_backtest": "2026-12-08"}))
    b = {m["id"]: m for m in MC.build("nfl", tmp_path)["models"]}
    assert "stale" not in b["linear"] and "stale" not in b["qb"]


def test_stamp_writes_runs(tmp_path, monkeypatch):
    import datetime as dt

    from hike2vec import config
    monkeypatch.setattr(config, "ARTIFACTS", tmp_path)
    MC.stamp("ep", when=dt.date(2026, 12, 2))
    MC.stamp("game_models", "game_backtest", when=dt.date(2026, 12, 2))
    assert json.loads((tmp_path / "runs.json").read_text()) == {"ep": "2026-12-02", "game_backtest": "2026-12-02",
                                                                "game_models": "2026-12-02"}


def test_quoted_settings_match_the_code():
    from hike2vec import config, players, qb, ratings
    if config.COLLEGE:
        pytest.skip("the NFL settings are checked in an NFL process")
    cards = {m["id"]: m for m in MC.build("nfl")["models"]}
    assert f"K {ratings.ELO_K:g}, home edge {ratings.ELO_HFA:g}" in cards["elo"]["approach"]
    k = ratings.KAL
    assert f"weekly drift {k['week_sd']:g} points, {round(100 * k['carry'])}% carried" in cards["kalman"]["approach"]
    assert f"home edge {k['hfa']:.1f}" in cards["kalman"]["approach"]
    assert f"worth {qb.K_SHRINK:g} plays" in cards["qb"]["approach"]
    assert f"Questionable starts {round(100 * qb.P_START_QUESTIONABLE)}%" in cards["qb"]["approach"]
    assert f"with that listing {round(100 * qb.P_RETURN_QUESTIONABLE)}%" in cards["qb"]["approach"]
    assert qb.W_QBR == 0.5 and "Half EPA per play" in cards["qb"]["approach"]
    assert round(100 * qb.DECAY) == 60 and "60%" in cards["qb"]["approach"]
    r = players.ROLE
    assert f"{r['db'][0]:g} dropbacks, {r['rush'][0]:g} rushes, {r['tgt'][0]:g} targets" in cards["player_epa"]["approach"]


def test_site_build_writes_models_json(tmp_path):
    (tmp_path / "docs" / "cfb" / "data").mkdir(parents=True)
    MC.write_all(tmp_path)
    d = json.loads((tmp_path / "docs" / "cfb" / "data" / "models.json").read_text())
    assert d["league"] == "cfb" and any(m["id"] == "cfp_selection" for m in d["models"])
    assert not (tmp_path / "docs" / "nfl" / "data" / "models.json").exists()


@pytest.mark.parametrize("lg", MC.LEAGUES)
def test_edge_card_reads_the_stored_fit(lg):
    e = json.loads((MC.ROOT / "artifacts" / lg / "edge.json").read_text())
    cards = {m["id"]: m for m in MC.build(lg)["models"]}
    card = cards["edge"]
    assert f"For spreads b is {e['spread']['b']:.2f}" in card["approach"]
    tiles = {t["k"]: t["v"] for t in card["perf"]["tiles"]}
    assert tiles["Spread bets"] == f"{e['spread']['replay']['bets']['n']:,}"
    if "total" in e:
        assert f"over {e['total']['n']:,} games" in cards["total"]["perf"]["text"]


def test_track_record_note_reads_track_json(tmp_path):
    (tmp_path / "artifacts" / "nfl").mkdir(parents=True)
    (tmp_path / "artifacts" / "nfl" / "backtest.json").write_text(json.dumps({"subsets": {"all": {
        "blend": {"n": 10, "log_loss": 0.6, "brier": 0.2, "accuracy": 0.6, "rmse": 13.0}}}}))
    (tmp_path / "docs" / "data").mkdir(parents=True)
    (tmp_path / "docs" / "data" / "track.json").write_text(json.dumps({"leagues": {"nfl": {
        "since": "2026-12-07T12:00:00Z", "summary": {"n": 1, "closer": 0.0, "miss_model": 23.8, "miss_line": 19.5}}}}))
    blend = next(m for m in MC.build("nfl", tmp_path)["models"] if m["id"] == "blend")
    assert blend["perf"]["notes"][-1].startswith("Track record since Dec 7: 1 forecast locked 48 hours")
