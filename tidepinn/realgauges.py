"""Real tide gauges: download, hourly averaging, clean-up, and use as model inputs.

Source: IOC Sea Level Station Monitoring Facility (www.ioc-sealevelmonitoring.org),
raw real-time data. These are the only free, machine-readable gauges inside the
wider study box (49.10-49.90 N, 3.0-1.5 W); there is no public feed for Guernsey.
"""

from __future__ import annotations

import json
import time
import urllib.request
from pathlib import Path

import numpy as np

from . import harmonics
from .region import REGION

GAUGE_DIR = Path("data") / "real_gauges"
# IOC code: (name, lat, lon), from the active region file (Channel Islands: St Helier,
# Dielette, Cherbourg). Codes: https://www.ioc-sealevelmonitoring.org/list.php
REAL_GAUGES = {code: (str(v[0]), float(v[1]), float(v[2])) for code, v in REGION["real_gauges"].items()}
IOC_URL = ("https://www.ioc-sealevelmonitoring.org/service.php?query=data&code={code}"
           "&timestart={a}&timestop={b}&format=json")


def download(code: str, year: int = 2025, gauge_dir: Path = GAUGE_DIR) -> None:
    """Fetch one year of raw readings, one request per month (skips months already saved)."""
    gauge_dir.mkdir(parents=True, exist_ok=True)
    for month in range(1, 13):
        path = gauge_dir / f"ioc_{code}_{year}-{month:02d}.json"
        if path.exists():
            continue
        a = f"{year}-{month:02d}-01T00:00:00"
        b = f"{year + month // 12}-{month % 12 + 1:02d}-01T00:00:00"
        req = urllib.request.Request(IOC_URL.format(code=code, a=a, b=b),
                                     headers={"User-Agent": "tide-research-script"})
        with urllib.request.urlopen(req, timeout=120) as r:
            path.write_bytes(r.read())
        print(f"  {path}")
        time.sleep(1.0)  # be polite to the public service


def load_observed(code: str, year: int = 2025, gauge_dir: Path = GAUGE_DIR):
    """Hourly values from the raw 15-min (or finer) readings of the primary sensor:
    the mean of the readings within +-22.5 min of each full hour, so the value is
    centred on the hour like the model's instantaneous hourly output.
    Returns (hourly array over the whole year with NaN gaps, sensor name)."""
    rows = []
    for path in sorted(gauge_dir.glob(f"ioc_{code}_{year}-*.json")):
        rows += json.loads(path.read_text())
    if not rows:
        raise FileNotFoundError(f"no gauge data for {code} in {gauge_dir}: download it first")
    sensors: dict[str, int] = {}
    for r in rows:
        sensors[r["sensor"]] = sensors.get(r["sensor"], 0) + 1
    sensor = max(sensors, key=sensors.get)
    t = np.array([np.datetime64(r["stime"].replace(" ", "T")) for r in rows if r["sensor"] == sensor])
    z = np.array([r["slevel"] for r in rows if r["sensor"] == sensor], dtype=float)
    t0 = np.datetime64(f"{year}-01-01T00:00:00")
    minutes = (t - t0) / np.timedelta64(1, "m")
    hour = np.rint(minutes / 60.0).astype(int)
    n_hours = int((np.datetime64(f"{year + 1}-01-01T00:00:00") - t0) / np.timedelta64(1, "h"))
    keep = (np.abs(minutes - 60.0 * hour) <= 22.5) & (hour >= 0) & (hour < n_hours) & np.isfinite(z)
    hour, z = hour[keep], z[keep]
    total = np.bincount(hour, weights=z, minlength=n_hours)
    count = np.bincount(hour, minlength=n_hours)
    hourly = np.where(count >= 2, total / np.maximum(count, 1), np.nan)   # >= 2 readings near the hour
    return hourly, sensor


def despike(t, z, om, n_sigma: float = 8.0):
    """Drop gross errors: points more than n_sigma robust standard deviations from a tidal fit."""
    ok = np.isfinite(z)
    c = harmonics.fit(t[ok], z[ok, None], om)
    resid = z - harmonics.predict(c, t, om)[:, 0]
    mad = np.nanmedian(np.abs(resid - np.nanmedian(resid))) * 1.4826
    return np.where(np.abs(resid) <= n_sigma * mad, z, np.nan)


def inject(td, gauge_idx, labels, train_mask):
    """Copy of `td` whose sea level at the REAL gauges (labels 'real:<code>') is
    replaced by the observed hourly series (NaN where the gauge has no data).

    Real gauges report against their own local datum, so each series keeps only
    its variations: its mean over the training period is set equal to the model's
    mean at that cell. Everything else (tide, surges, timing) is the real gauge's.
    Only the sea level the methods are given changes; scoring still uses `td`.
    """
    from dataclasses import replace
    year = int(str(td.t0)[:4])
    if not str(td.t0).startswith(f"{year}-01-01T00:00"):
        raise ValueError("real gauges expect data starting on 1 January")
    om = harmonics.omegas_rad_per_hour()
    h = td.h.copy()
    hours = np.rint(td.t_hours).astype(int)
    for k, lab in zip(gauge_idx, labels):
        if not lab.startswith("real:"):
            continue
        obs, _ = load_observed(lab.split(":", 1)[1], year)
        obs = despike(np.arange(obs.size, dtype=float), obs, om)
        series = np.full(hours.size, np.nan)
        ok = (hours >= 0) & (hours < obs.size)
        series[ok] = obs[hours[ok]]
        fit_ok = train_mask & np.isfinite(series)
        series = series - series[fit_ok].mean() + float(td.h[fit_ok, k].mean())
        h[:, k] = series.astype(np.float32)
    return replace(td, h=h)
