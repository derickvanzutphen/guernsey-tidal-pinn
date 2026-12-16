"""Loading a second year must line up cell-for-cell and hour-for-hour with the first."""

import numpy as np
import pandas as pd
import xarray as xr

from tidepinn import data


def _write_year(d, year, ny=3, nx=4, land=(0, 0), hours=5):
    lat = np.linspace(49.2, 49.3, ny)
    lon = np.linspace(-3.0, -2.9, nx)
    time = pd.date_range(f"{year}-01-01", periods=hours, freq="h")
    rng = np.random.default_rng(year)
    fields = {k: rng.normal(size=(hours, ny, nx)).astype("float32") for k in ("zos", "ubar", "vbar")}
    for f in fields.values():
        f[:, land[0], land[1]] = np.nan
    coords = {"time": time, "latitude": lat, "longitude": lon}
    dims = ("time", "latitude", "longitude")
    xr.Dataset({"zos": (dims, fields["zos"])}, coords=coords).to_netcdf(d / f"amm15_sea_level_{year}.nc")
    xr.Dataset({"ubar": (dims, fields["ubar"]), "vbar": (dims, fields["vbar"])},
               coords=coords).to_netcdf(d / f"amm15_currents_{year}.nc")
    return fields


def test_load_year_like_aligns_cells_and_time(tmp_path):
    ny, nx = 3, 4
    depth = np.full((ny, nx), 20.0)
    depth[0, 0] = np.nan
    xr.Dataset({"deptho": (("latitude", "longitude"), depth),
                "mask": (("latitude", "longitude"), np.isfinite(depth).astype("int8"))},
               coords={"latitude": np.linspace(49.2, 49.3, ny), "longitude": np.linspace(-3.0, -2.9, nx)}
               ).to_netcdf(tmp_path / "amm15_statics.nc")
    _write_year(tmp_path, 2025)
    f26 = _write_year(tmp_path, 2026)

    ref = data.load_netcdf(tmp_path, 2025)
    nxt = data.load_year_like(tmp_path, 2026, ref)

    assert ref.n_ocean == ny * nx - 1
    np.testing.assert_array_equal(nxt.rows, ref.rows)
    np.testing.assert_array_equal(nxt.cols, ref.cols)
    # 2025 has 365 days, so 2026-01-01T00 is hour 8760 counted from 2025-01-01T00
    np.testing.assert_allclose(nxt.t_hours, 8760 + np.arange(5))
    assert nxt.t0 == ref.t0
    np.testing.assert_array_equal(nxt.h, f26["zos"][:, ref.rows, ref.cols])
    np.testing.assert_array_equal(nxt.v, f26["vbar"][:, ref.rows, ref.cols])
