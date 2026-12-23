"""Tests for the grid solver, the grouped/cell loss helpers and the region files.
Run: python -m pytest tests"""

import json
from pathlib import Path

import numpy as np
import pytest

from tidepinn import experiment, harmonics, region
from tidepinn.constants import CONSTITUENTS_DEG_PER_HOUR, GRAVITY, M2_RAD_PER_S, OMEGA_EARTH, R_EARTH
from tidepinn.data import TideData
from tidepinn.geometry import ocean_quads, sample_groups, wet_triples
from tidepinn.inverse import InverseConfig, Operators, _solve_constituent
from tidepinn.train import cell_norm, grid_of, map_cells

ROOT = Path(__file__).resolve().parents[1]


def _sea(ny=24, nx=20, depth=50.0, island=False, lat0=49.2, lon0=-3.0, step=0.015):
    lat, lon = lat0 + step * np.arange(ny), lon0 + step * np.arange(nx)
    d = np.full((ny, nx), depth)
    if island:
        d[8:12, 7:11] = 0.0
    rows, cols = np.nonzero(d > 0)
    z = np.zeros((4, rows.size), np.float32)
    return TideData(lat, lon, d, d > 0, rows, cols, np.arange(4.0), "2025-01-01T00:00:00", z, z, z)


def test_grid_solver_recovers_a_kelvin_wave_from_a_few_gauges():
    """A Kelvin wave is an exact solution of the linear equations: currents are
    v = sqrt(g/H) eta, u = 0. The solver must find them from sea level at 8 points."""
    td = _sea()
    H = 50.0
    lat, lon = td.cell_latlon()
    c = np.sqrt(GRAVITY * H)
    f = 2 * OMEGA_EARTH * np.sin(np.deg2rad(td.lat.mean()))
    x = R_EARTH * np.cos(np.deg2rad(td.lat.mean())) * np.deg2rad(lon - lon.max())
    y = R_EARTH * np.deg2rad(lat - lat.min())
    eta = 3.0 * np.exp(f * x / c) * np.exp(-1j * M2_RAD_PER_S * y / c)
    gauges = np.random.default_rng(0).choice(td.n_ocean, 8, replace=False)
    cfg = InverseConfig(w_smooth=1.0, w_smooth_h=10.0, w_mass=1e-2)
    o = Operators(td, 1)
    sol = _solve_constituent(o, cfg, M2_RAD_PER_S, np.zeros(o.m), gauges, eta[gauges])
    v = np.sqrt(GRAVITY / H) * eta
    size = np.sqrt(np.mean(np.abs(v) ** 2))
    err = np.sqrt(np.mean(np.abs(sol[1]) ** 2 + np.abs(sol[2] - v) ** 2))
    assert err < 0.05 * size
    assert np.abs(sol[0] - eta).max() < 0.05


def test_groups_stay_together_and_in_the_water():
    td = _sea(island=True)
    q = ocean_quads(td)
    xn, yn = sample_groups(q, td, 200, 4, 1.5, np.random.default_rng(1))
    ny, nx = td.ocean.shape
    col, row = (xn + 1) / 2 * (nx - 1), (yn + 1) / 2 * (ny - 1)
    wet = {tuple(a) for a in q.tolist()}
    assert all((int(r), int(c)) in wet for r, c in zip(np.floor(row), np.floor(col)))
    for a in (col, row):
        g = a.reshape(-1, 4)
        assert (g.max(1) - g.min(1)).max() <= 3.0 + 1e-9        # +-1.5 cells


def test_wet_triples_are_neighbours_in_a_line():
    td = _sea(island=True)
    t = wet_triples(td)
    r, c = td.rows[t], td.cols[t]
    np.testing.assert_array_equal(r[:, 0] + r[:, 2], 2 * r[:, 1])
    np.testing.assert_array_equal(c[:, 0] + c[:, 2], 2 * c[:, 1])
    assert set(np.abs(r[:, 2] - r[:, 0]) + np.abs(c[:, 2] - c[:, 0])) == {2}


def test_cells_map_onto_a_bigger_grid():
    small = _sea(ny=10, nx=8, lat0=49.2 + 5 * 0.015, lon0=-3.0 + 4 * 0.015)
    big = _sea()
    k = map_cells(small, np.arange(small.n_ocean), big)
    for a, b in zip(small.cell_latlon(), big.cell_latlon(k)):
        np.testing.assert_allclose(a, b, atol=1e-9)
    # network inputs for the same places agree, whichever grid the cells come from
    np.testing.assert_allclose(cell_norm(small, grid=grid_of(big)), cell_norm(big, k), atol=1e-9)
    with pytest.raises(ValueError):
        map_cells(big, np.arange(big.n_ocean), small)


def test_hybrid_is_the_plain_average():
    a, b = [np.ones((3, 2))] * 3, [np.full((3, 2), 3.0)] * 3
    assert all(np.array_equal(c, np.full((3, 2), 2.0)) for c in experiment.hybrid_coefs(a, b))


@pytest.mark.parametrize("path", sorted((ROOT / "regions").glob("*.json")), ids=lambda p: p.stem)
def test_region_files_are_complete_and_inside_their_box(path):
    reg = region.load(path)
    b = reg["box"]
    assert b["lon_min"] < b["lon_max"] and b["lat_min"] < b["lat_max"]
    for key in ("harbours", "current_sites"):
        for name, (la, lo) in reg[key].items():
            assert b["lat_min"] <= la <= b["lat_max"] and b["lon_min"] <= lo <= b["lon_max"], name
    if reg.get("timeseries_site"):
        assert reg["timeseries_site"] in reg["current_sites"]


def test_other_regions_never_write_into_the_published_results(tmp_path):
    p = tmp_path / "my_coast.json"
    p.write_text(json.dumps({"name": "x", "box": {}, "years": {}}))
    assert region.load(p)["out_dir"] == "outputs/my_coast"
    assert region.load(region.DEFAULT_FILE)["out_dir"] == "outputs"
