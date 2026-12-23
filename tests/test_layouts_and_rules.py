"""Tests for the gauge-layout language, gap-tolerant tide fitting and the
pre-registered tuning rule.  Run: python -m pytest tests"""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from tidepinn import experiment, harmonics
from tidepinn.data import TideData
from tidepinn.geometry import distance_to_land, gauge_layout

ROOT = Path(__file__).resolve().parents[1]


def _toy(ny=10, nx=12, hours=48) -> TideData:
    lat, lon = np.linspace(49.2, 49.5, ny), np.linspace(-3.0, -2.5, nx)
    depth = np.full((ny, nx), 30.0)
    depth[3:6, 4:7] = 0.0                                   # an island
    ocean = depth > 0
    rows, cols = np.nonzero(ocean)
    z = np.zeros((hours, rows.size), np.float32)
    return TideData(lat, lon, depth, ocean, rows, cols, np.arange(hours, dtype=float),
                    "2025-01-01T00:00:00", z, z.copy(), z.copy())


def test_random_layout_is_reproducible_and_distinct():
    td = _toy()
    a, la = gauge_layout(td, "random:7:3")
    b, _ = gauge_layout(td, "random:7:3")
    c, _ = gauge_layout(td, "random:7:4")
    np.testing.assert_array_equal(a, b)
    assert len(set(a.tolist())) == 7 == len(la)
    assert not np.array_equal(a, c)


def test_point_combination_and_coast_parts():
    td = _toy()
    g, lab = gauge_layout(td, "pt:49.2:-3.0")
    assert g.tolist() == [0]                                # the south-west corner cell
    both, _ = gauge_layout(td, "pt:49.2:-3.0+pt:49.2:-3.0+random:3:0")
    assert len(both) == 4                                   # the duplicate point counts once
    coast, _ = gauge_layout(td, "coast:5:0")
    d = distance_to_land(td)[td.rows[coast], td.cols[coast]]
    assert len(coast) == 5 and np.all(d == 1)


def test_layout_tags_are_safe_folder_names():
    assert experiment.layout_tag("random:25:0") == "random-25-s0"
    tag = experiment.layout_tag("real+pt:49.455:-2.528")
    assert "/" not in tag and ":" not in tag and "+" not in tag


def test_fit_tolerates_gaps_and_matches_when_there_are_none():
    om = harmonics.omegas_rad_per_hour(["M2", "S2", "K1"])
    t = np.arange(0, 24 * 60, 1.0)
    true = np.array([[0.3, 2.5, -1.0, 0.4, 0.7, 0.2, -0.1],
                     [0.0, 1.0, 0.5, 0.0, -0.3, 0.1, 0.2]]).T
    y = harmonics.basis(t, om) @ true
    full = harmonics.fit(t, y, om)
    gappy = y.copy()
    gappy[100:900, 0] = np.nan                              # a month-long outage at one gauge
    gappy[::7, 1] = np.nan
    np.testing.assert_allclose(full, true, atol=1e-8)
    np.testing.assert_allclose(harmonics.fit(t, gappy, om), true, atol=1e-8)


def _night_run():
    spec = importlib.util.spec_from_file_location("night_run", ROOT / "tools" / "night_run.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_tuning_rule():
    nr = _night_run()
    base = {"vec": 0.300, "peak": 0.70}
    assert nr.helps({"vec": 0.290, "peak": 0.70}, base)          # clearly lower error
    assert not nr.helps({"vec": 0.296, "peak": 0.70}, base)      # within seed noise
    assert nr.helps({"vec": 0.303, "peak": 0.76}, base)          # same error, clearly stronger peaks
    assert not nr.helps({"vec": 0.250, "peak": 0.60}, base)      # lower error bought with weaker peaks


@pytest.mark.skipif(not (ROOT / "data" / "processed_amm15_2025.npz").exists(), reason="needs the processed data")
def test_harbour_leave_one_out_on_real_grid():
    td = experiment.load_region("channel")
    full, lab = gauge_layout(td, "harbours")
    for k in range(len(full)):
        g, _ = gauge_layout(td, f"harbours~{k}")
        assert sorted(g.tolist()) == sorted(np.delete(full, k).tolist())
