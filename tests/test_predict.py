"""The published tide file works on its own, with numpy only."""

import numpy as np

import predict


def test_published_tide_file_gives_a_sensible_tide():
    tide = predict.load()
    cell, km = predict.nearest(tide, 49.455, -2.528)              # St Peter Port
    assert km < 2
    _, h, u, v = predict.predict(tide, np.datetime64("2027-03-15", "h"), 24 * 15, [cell])
    assert 6 < np.ptp(h) < 11                                     # Guernsey's spring range is about 9 m
    assert 0.2 < np.hypot(u, v).max() < 5
