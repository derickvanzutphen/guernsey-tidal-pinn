"""Tests for the coastline used to draw maps. Run: python -m pytest tests"""

import numpy as np

from tidepinn import coast
from tools.fetch_coastline import clip, join, simplify

BOX = (0.0, 0.0, 10.0, 10.0)


def _area(ring):
    p = np.array(ring)
    return np.sum(p[:-1, 0] * p[1:, 1] - p[1:, 0] * p[:-1, 1]) / 2


def _land(ways):
    return clip(*join(ways), BOX)


def test_island_in_two_pieces_is_joined():
    land = _land([[(2, 2), (4, 2), (4, 4)], [(4, 4), (2, 4), (2, 2)]])
    assert len(land) == 1 and _area(land[0]) == 4


def test_mainland_is_closed_along_the_map_edge_on_the_land_side():
    """OpenStreetMap keeps land on the left of the line."""
    south = _land([[(12, 3), (-2, 3)]])               # heading west: land to the south
    north = _land([[(-2, 3), (12, 3)]])               # heading east: land to the north
    assert [round(_area(x[0])) for x in (south, north)] == [30, 70]


def test_island_cut_by_the_edge_and_two_coasts_facing_each_other():
    assert _area(_land([[(8, 4), (12, 4), (12, 6), (8, 6), (8, 4)]])[0]) == 4
    strait = _land([[(12, 3), (-2, 3)], [(-2, 7), (12, 7)]])
    assert sorted(round(_area(x)) for x in strait) == [30, 30]


def test_simplify_keeps_corners_and_drops_straight_points():
    pts = np.array([[0, 0], [50, 0.1], [100, 0], [100, 100.0]])
    assert simplify(pts, 5.0) == [0, 2, 3]


def test_fill_land_changes_only_land():
    g = np.array([[1.0, np.nan, np.nan], [1.0, np.nan, 3.0]])
    f = coast.fill_land(g)
    assert not np.isnan(f).any()
    assert np.array_equal(f[~np.isnan(g)], g[~np.isnan(g)])


def test_published_region_has_its_islands():
    rings = coast.outlines()
    inside = lambda lon, lat: any(r[:, 0].min() < lon < r[:, 0].max() and r[:, 1].min() < lat < r[:, 1].max() for r in rings)
    assert inside(-2.58, 49.45) and inside(-2.20, 49.715) and inside(-2.36, 49.43)
