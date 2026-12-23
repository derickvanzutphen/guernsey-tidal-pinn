"""Load the Copernicus AMM15 (1.5 km) files into one compact object.

Inputs (from NWSHELF_ANALYSISFORECAST_PHY_004_013):
    amm15_sea_level_<year>.nc  zos         hourly sea-surface height (m)
    amm15_currents_<year>.nc   ubar, vbar  hourly DEPTH-AVERAGED velocity (m/s)
    amm15_statics.nc           deptho, mask

2025 is the main data set (train Jan-Sep, test Oct-Dec). 2026 is an extra,
completely unseen test year, loaded with load_year_like().

The "ocean" used everywhere is where ubar is defined. That drops ~24 very
shallow cells (< 8 m) that carry a sea level but no velocity; they dry out or
sit on the model's wetting/drying boundary.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .region import REGION

PROCESSED_NAME = "processed_amm15_2025.npz"


@dataclass
class TideData:
    lat: np.ndarray          # (ny,) degrees, ascending
    lon: np.ndarray          # (nx,) degrees, ascending
    depth: np.ndarray        # (ny, nx) metres, 0 on land
    ocean: np.ndarray        # (ny, nx) bool, where currents are defined
    rows: np.ndarray         # (N,) row index of each ocean cell
    cols: np.ndarray         # (N,) column index of each ocean cell
    t_hours: np.ndarray      # (T,) hours since t0
    t0: str                  # ISO time of t_hours == 0
    h: np.ndarray            # (T, N) sea level, float32
    u: np.ndarray            # (T, N) eastward depth-averaged velocity, float32
    v: np.ndarray            # (T, N) northward depth-averaged velocity, float32

    @property
    def n_ocean(self) -> int:
        return self.rows.size

    def cell_latlon(self, idx=None) -> tuple[np.ndarray, np.ndarray]:
        idx = np.arange(self.n_ocean) if idx is None else np.asarray(idx)
        return self.lat[self.rows[idx]], self.lon[self.cols[idx]]

    def time_split(self, split_iso: str) -> tuple[np.ndarray, np.ndarray]:
        """Boolean masks (train, test) over time: train strictly before split."""
        t_split = (np.datetime64(split_iso) - np.datetime64(self.t0)) / np.timedelta64(1, "h")
        train = self.t_hours < t_split
        return train, ~train


def load_netcdf(data_dir: str | Path, year: int = 2025) -> TideData:
    """Read the raw NetCDF files for one year, validate them and return a TideData."""
    import xarray as xr

    data_dir = Path(data_dir)
    ssh = xr.open_dataset(data_dir / f"amm15_sea_level_{year}.nc")
    cur = xr.open_dataset(data_dir / f"amm15_currents_{year}.nc")
    sta = xr.open_dataset(data_dir / "amm15_statics.nc")

    lat = ssh["latitude"].values.astype(np.float64)
    lon = ssh["longitude"].values.astype(np.float64)
    for name, ds in (("currents", cur), ("statics", sta)):
        if not (np.allclose(ds["latitude"].values, lat) and np.allclose(ds["longitude"].values, lon)):
            raise ValueError(f"{name} grid does not match the sea-level grid")
    if not np.array_equal(ssh["time"].values, cur["time"].values):
        raise ValueError("sea-level and current time axes differ")
    if np.any(np.diff(lat) <= 0) or np.any(np.diff(lon) <= 0):
        raise ValueError("expected ascending latitude and longitude")

    times = ssh["time"].values
    step = np.unique(np.diff(times).astype("timedelta64[m]").astype(int))
    if step.tolist() != [60]:
        raise ValueError(f"expected a regular hourly time axis, got steps {step} minutes")

    zos = ssh["zos"].values.astype(np.float32)        # (T, ny, nx)
    ubar = cur["ubar"].values.astype(np.float32)
    vbar = cur["vbar"].values.astype(np.float32)
    depth = np.nan_to_num(sta["deptho"].values.astype(np.float64), nan=0.0)

    ocean = (~np.isnan(ubar).any(axis=0)) & (~np.isnan(vbar).any(axis=0)) \
        & (~np.isnan(zos).any(axis=0)) & (depth > 0)
    depth = np.where(ocean, depth, 0.0)
    rows, cols = np.where(ocean)

    t0 = times[0]
    t_hours = ((times - t0) / np.timedelta64(1, "h")).astype(np.float64)

    return TideData(
        lat=lat, lon=lon, depth=depth, ocean=ocean, rows=rows, cols=cols,
        t_hours=t_hours, t0=str(np.datetime_as_string(t0, unit="s")),
        h=zos[:, rows, cols], u=ubar[:, rows, cols], v=vbar[:, rows, cols],
    )


def load_year_like(data_dir: str | Path, year: int, ref: TideData) -> TideData:
    """Load another year on exactly the same ocean cells as `ref`, with time
    counted in hours from ref.t0, so harmonic phases fitted on `ref` carry over."""
    other = load_netcdf(data_dir, year)
    if not (np.allclose(other.lat, ref.lat) and np.allclose(other.lon, ref.lon)):
        raise ValueError(f"{year} grid does not match the reference grid")
    pos = {(r, c): i for i, (r, c) in enumerate(zip(other.rows, other.cols))}
    missing = [(r, c) for r, c in zip(ref.rows, ref.cols) if (r, c) not in pos]
    if missing:
        raise ValueError(f"{len(missing)} reference ocean cells have gaps in {year}")
    idx = np.array([pos[(r, c)] for r, c in zip(ref.rows, ref.cols)])
    shift = (np.datetime64(other.t0) - np.datetime64(ref.t0)) / np.timedelta64(1, "h")
    return TideData(
        lat=ref.lat, lon=ref.lon, depth=ref.depth, ocean=ref.ocean, rows=ref.rows, cols=ref.cols,
        t_hours=other.t_hours + shift, t0=ref.t0,
        h=other.h[:, idx], u=other.u[:, idx], v=other.v[:, idx],
    )


def save(td: TideData, path: str | Path) -> None:
    np.savez_compressed(
        path, lat=td.lat, lon=td.lon, depth=td.depth, ocean=td.ocean, rows=td.rows,
        cols=td.cols, t_hours=td.t_hours, t0=np.array(td.t0), h=td.h, u=td.u, v=td.v,
    )


def load(path: str | Path | None = None) -> TideData:
    """Load the processed file written by 01_prepare_data.py (default: the active region's)."""
    path = Path(path) if path is not None else Path(REGION["data_dir"]) / PROCESSED_NAME
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run `python 01_prepare_data.py` first")
    z = np.load(path, allow_pickle=False)
    return TideData(
        lat=z["lat"], lon=z["lon"], depth=z["depth"], ocean=z["ocean"], rows=z["rows"],
        cols=z["cols"], t_hours=z["t_hours"], t0=str(z["t0"]), h=z["h"], u=z["u"], v=z["v"],
    )
