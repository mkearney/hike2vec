"""The logo carries a page's one copy of the ball, and every other ball on the page points at it (hike2vec/brand.py).
A ball that points at nothing draws nothing and raises no error, so these check the pages' HTML."""
import re

import pytest

from hike2vec import brand, share, site


@pytest.fixture(autouse=True)
def no_data(tmp_path, monkeypatch):
    for module in (share, site):
        monkeypatch.setattr(module, "SITE_ROOT", tmp_path)      # the pages build without any published data


def test_every_ball_points_at_the_one_in_the_logo():
    pages = {"home": site.chooser_page(), "league": site.league_page("nfl"), "top 25": site.top25_page("cfb"),
             "missing page": site.fallback_page(), "favicon": brand.favicon().replace("'", '"')}
    for name, page in pages.items():
        ids = re.findall(r'id="(h2v-[a-z]+)"', page)
        used = set(re.findall(r'(?:href="|url\()(?:#|%23)(h2v-[a-z]+)', page))
        assert used and used <= set(ids), name
        assert len(ids) == len(set(ids)), name


def test_app_templates_only_use_what_the_logo_carries():
    used = set(re.findall(r'#(h2v-[a-z]+)', brand.templates()))
    assert used == {"h2v-ball", "h2v-dot"}
    assert all(f'id="{k}"' in brand.logo() for k in used)


def test_the_ball_is_drawn_and_its_laces_fit():
    assert "<image" not in brand.logo()
    for dot in (False, True):
        for (ax, ay), (bx, by), w in brand._laces(dot):
            assert max(abs(ax), abs(bx)) + w / 2 < brand.STRIPE[0]           # clear of the stripes
            assert max(abs(ay), abs(by)) + w / 2 < 20                        # and well inside the ball
