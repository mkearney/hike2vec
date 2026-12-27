"""share.py: what a team's share picture says matches the team's own page."""
from hike2vec.share import _ranks


def test_a_picture_ranks_a_team_like_its_page():
    teams = [{"slug": s, "conf": c, "off": o} for s, c, o in
             (("a", "FBS", 40.0), ("b", "FCS", 38.0), ("c", "FBS", 30.0), ("d", "FBS", 30.0), ("e", "FBS", 20.0))]
    # college ranks FBS and FCS apart, and a tie shares the better rank
    assert _ranks("cfb", teams, "off", True) == {"a": "1st", "b": "1st", "c": "2nd", "d": "2nd", "e": "4th"}
    assert _ranks("cfb", teams, "off", False) == {"a": "4th", "b": "1st", "c": "2nd", "d": "2nd", "e": "1st"}
    assert _ranks("nfl", teams, "off", True) == {"a": "1st", "b": "2nd", "c": "3rd", "d": "3rd", "e": "5th"}
