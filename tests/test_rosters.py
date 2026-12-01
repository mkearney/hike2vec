"""The daily roster log: first and last day each player was seen on each team."""
import datetime as dt

from hike2vec import pipeline


def test_store_rosters(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "ROSTERS", tmp_path)
    d1, d2, d3 = dt.date(2027, 8, 1), dt.date(2027, 8, 2), dt.date(2027, 8, 9)
    a = {"team_id": "1", "id": "10", "name": "A", "pos": "LB", "jersey": "5", "exp": None, "status": "Active"}
    b = {"team_id": "1", "id": "11", "name": "B", "pos": "CB", "jersey": "2", "exp": None, "status": "Active"}
    pipeline.store_rosters([a, b], 2027, d1)
    pipeline.store_rosters([a, b], 2027, d1)                       # a second run the same day counts once
    pipeline.store_rosters([a], 2027, d2)                          # B leaves
    t = pipeline.store_rosters([a, {**b, "team_id": "2"}], 2027, d3)  # ... and turns up on team 2
    r = {(x.team_id, x.athlete_id): x for x in t.itertuples()}
    assert len(t) == 3
    assert r[("1", "10")].first_seen == d1 and r[("1", "10")].last_seen == d3 and r[("1", "10")].days == 3
    assert r[("1", "11")].first_seen == d1 and r[("1", "11")].last_seen == d1 and r[("1", "11")].days == 1
    assert r[("2", "11")].first_seen == d3 and r[("2", "11")].days == 1
    assert (tmp_path / "2027.parquet").exists()
    assert len(pipeline.store_rosters([], 2027, d3)) == 3          # a failed fetch leaves the log alone
