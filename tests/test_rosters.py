"""The daily roster log: first and last day each player was seen on each team."""
import datetime as dt

import pandas as pd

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


def test_practice_reports_for_the_next_game(monkeypatch, tmp_path):
    from hike2vec import contracts, roster
    pd.DataFrame({"season": 2026, "week": [16, 17], "espn": [1.0, 2.0], "home_team": "HOU", "away_team": ["KC", "LV"]}).to_csv(tmp_path / "games.csv")
    row = lambda team, week, pid, pos, status, how: dict(team=team, week=week, gsis_id=pid, position=pos, report_status=status, practice_status=how)      # noqa: E731
    pd.DataFrame([row("HOU", 16, "a", "QB", "Questionable", "Did Not Participate In Practice"),       # last week's report
                  row("HOU", 17, "a", "QB", "Questionable", "Limited Participation in Practice"),
                  row("LV", 17, "b", "QB", None, "Full Participation in Practice"),                   # not listed Questionable
                  row("LV", 17, "c", "QB", "Questionable", "\n"),
                  row("LV", 17, "d", "WR", "Questionable", "Full Participation in Practice")]).to_parquet(tmp_path / "injuries_2026.parquet")
    monkeypatch.setattr(roster, "_file", lambda tag, name, fresh: str(tmp_path / name))
    monkeypatch.setattr(contracts, "espn_ids", lambda s: pd.DataFrame({"gsis_id": list("abcd"), "id": ["1", "2", "3", "4"]}))
    up = pd.DataFrame({"event_id": ["2"], "date": ["2027-01-03T18:00Z"]})
    assert roster.practice(up, 2026) == {"1": "limited"}
    monkeypatch.setattr(roster, "_file", lambda *a: str(tmp_path / "missing"))
    assert roster.practice(up, 2026) == {}
