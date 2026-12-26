"""College teams the feed lists as black, or without a color, get their own (teamcolors.py)."""
import gzip
import json

from hike2vec import pipeline
from hike2vec.teamcolors import COLORS, college_colors


def test_colors_are_hex():
    assert all(c is None or (len(c) == 6 and int(c, 16) >= 0) for pair in COLORS.values() for c in pair)
    assert college_colors("2900", "000000", None) == ("512873", None)      # St. Thomas isn't black
    assert college_colors("61", "ba0c2f", "000000") == ("ba0c2f", "000000")


def test_college_teams_get_their_colors(tmp_path, monkeypatch):
    team = lambda i, place, color, alt: {"id": i, "abbr": place[:3].upper(), "name": f"{place} Team", "nickname": "Team", "location": place, "color": color, "alt": alt, "logo": None}  # noqa: E731
    d = tmp_path / "summaries" / "2026"
    d.mkdir(parents=True)
    with gzip.open(d / "1.json.gz", "wt") as f:
        json.dump({"teams": [team("110242", "West Florida", None, None), team("61", "Georgia", "ba0c2f", "000000")]}, f)
    monkeypatch.setattr(pipeline.espn, "RAW", tmp_path)
    monkeypatch.setattr(pipeline, "COLLEGE", True)
    monkeypatch.setattr(pipeline, "league_teams", lambda season: ["110242", "61"])
    monkeypatch.setitem(pipeline.MEMBERS, 2026, {"110242": {"level": "FCS", "conf": "UAC"}, "61": {"level": "FBS", "conf": "SEC"}})
    m = pipeline.team_meta(None, {2026: []})
    assert (m["110242"]["color"], m["110242"]["alt"]) == ("0072ce", "00af66")
    assert (m["61"]["color"], m["61"]["alt"]) == ("ba0c2f", "000000")
