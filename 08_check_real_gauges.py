#!/usr/bin/env python3
"""Step 8: is the "truth" realistic? Compare the AMM15 model with REAL tide gauges.

    python 08_check_real_gauges.py --download     # first time: fetch the gauge data
    python 08_check_real_gauges.py

Everything else in this project treats the Copernicus AMM15 model as the truth.
This script checks that assumption against two real tide gauges just outside
the study box: St Helier (Jersey) and Dielette (Cotentin, France).

Real data: IOC Sea Level Station Monitoring Facility (www.ioc-sealevelmonitoring.org),
raw real-time data, 2025. Model data: AMM15 sea level at the nearest wet cell,
downloaded with (see README):
    copernicusmarine subset -i cmems_mod_nws_phy-ssh_anfc_1.5km-2D_PT1H-i -v zos \\
        -x -2.25 -X -2.0 -y 49.10 -Y 49.25 -t 2025-01-01 -T 2025-12-31T23:00:00 -f amm15_zos_2025_jersey.nc
    (and -x -1.95 -X -1.78 -y 49.48 -Y 49.62 ... -f amm15_zos_2025_dielette.nc)
into data/real_gauges/.

Writes outputs/real_gauges.json and outputs/figures/real_gauges.png.
"""

import argparse
import json
import time
import urllib.request
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from tidepinn import experiment, harmonics

GAUGE_DIR = Path("data") / "real_gauges"
GAUGES = {  # IOC code: (name, lat, lon, model file)
    "jers": ("St Helier, Jersey", 49.18, -2.12, "amm15_zos_2025_jersey.nc"),
    "diel": ("Dielette, France", 49.55, -1.86, "amm15_zos_2025_dielette.nc"),
}
YEAR = 2025
IOC_URL = ("https://www.ioc-sealevelmonitoring.org/service.php?query=data&code={code}"
           "&timestart={a}&timestop={b}&format=json")


def download(code: str) -> None:
    GAUGE_DIR.mkdir(parents=True, exist_ok=True)
    for month in range(1, 13):
        path = GAUGE_DIR / f"ioc_{code}_{YEAR}-{month:02d}.json"
        if path.exists():
            continue
        a = f"{YEAR}-{month:02d}-01T00:00:00"
        b = f"{YEAR + month // 12}-{month % 12 + 1:02d}-01T00:00:00"
        req = urllib.request.Request(IOC_URL.format(code=code, a=a, b=b),
                                     headers={"User-Agent": "tide-research-script"})
        with urllib.request.urlopen(req, timeout=120) as r:
            path.write_bytes(r.read())
        print(f"  {path}")
        time.sleep(1.0)  # be polite to the public service


def load_observed(code: str):
    """Hourly values from the raw 15-min (or finer) readings of the primary sensor:
    the mean of the readings within +-22.5 min of each full hour, so the value is
    centred on the hour like the model's instantaneous hourly output."""
    rows = []
    for path in sorted(GAUGE_DIR.glob(f"ioc_{code}_{YEAR}-*.json")):
        rows += json.loads(path.read_text())
    if not rows:
        raise FileNotFoundError(f"no gauge data for {code}: run with --download")
    sensors = {}
    for r in rows:
        sensors[r["sensor"]] = sensors.get(r["sensor"], 0) + 1
    sensor = max(sensors, key=sensors.get)
    t = np.array([np.datetime64(r["stime"].replace(" ", "T")) for r in rows if r["sensor"] == sensor])
    z = np.array([r["slevel"] for r in rows if r["sensor"] == sensor], dtype=float)
    t0 = np.datetime64(f"{YEAR}-01-01T00:00:00")
    minutes = (t - t0) / np.timedelta64(1, "m")
    hour = np.rint(minutes / 60.0).astype(int)
    n_hours = int((np.datetime64(f"{YEAR + 1}-01-01T00:00:00") - t0) / np.timedelta64(1, "h"))
    keep = (np.abs(minutes - 60.0 * hour) <= 22.5) & (hour >= 0) & (hour < n_hours) & np.isfinite(z)
    hour, z = hour[keep], z[keep]
    total = np.bincount(hour, weights=z, minlength=n_hours)
    count = np.bincount(hour, minlength=n_hours)
    hourly = np.where(count >= 2, total / np.maximum(count, 1), np.nan)   # >= 2 readings near the hour
    return hourly, sensor


def load_model(fname: str, lat: float, lon: float):
    """Hourly model sea level at the wet cell nearest to the gauge, and that cell's position."""
    import xarray as xr
    ds = xr.open_dataset(GAUGE_DIR / fname)
    zos = ds["zos"].values
    la, lo = ds["latitude"].values, ds["longitude"].values
    wet = ~np.isnan(zos).any(axis=0)
    km_lat = 111.2 * (la[:, None] - lat)
    km_lon = 111.2 * np.cos(np.deg2rad(lat)) * (lo[None, :] - lon)
    dist = np.where(wet, np.hypot(km_lat, km_lon), np.inf)
    i, j = np.unravel_index(np.argmin(dist), dist.shape)
    t0 = np.datetime64(f"{YEAR}-01-01T00:00:00")
    hours = ((ds["time"].values - t0) / np.timedelta64(1, "h")).astype(int)
    return hours, zos[:, i, j].astype(float), float(la[i]), float(lo[j]), float(dist[i, j])


def despike(t, z, om):
    """Drop gross errors: points more than 8 robust standard deviations from a tidal fit."""
    ok = np.isfinite(z)
    c = harmonics.fit(t[ok], z[ok, None], om)
    resid = z - harmonics.predict(c, t, om)[:, 0]
    mad = np.nanmedian(np.abs(resid - np.nanmedian(resid))) * 1.4826
    return np.where(np.abs(resid) <= 8 * mad, z, np.nan)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--download", action="store_true", help="fetch the IOC gauge data first (about 1 min)")
    args = ap.parse_args()

    om = harmonics.omegas_rad_per_hour()
    names = list(harmonics.CONSTITUENTS_DEG_PER_HOUR)
    m2, s2 = names.index("M2"), names.index("S2")
    results, panels = {}, []
    for code, (name, lat, lon, fname) in GAUGES.items():
        if args.download:
            download(code)
        obs, sensor = load_observed(code)
        hours, model, mla, mlo, dkm = load_model(fname, lat, lon)
        obs = obs[hours]
        t = hours.astype(float)
        obs = despike(t, obs, om)
        both = np.isfinite(obs) & np.isfinite(model)
        o = obs[both] - obs[both].mean()           # gauge datum is arbitrary: compare anomalies
        m = model[both] - model[both].mean()
        co = harmonics.fit(t[both], o[:, None], om)
        cm = harmonics.fit(t[both], m[:, None], om)
        amp_o, ph_o = harmonics.amplitude_phase(co)
        amp_m, ph_m = harmonics.amplitude_phase(cm)
        tide_o = harmonics.predict(co, t[both], om)[:, 0]
        tide_m = harmonics.predict(cm, t[both], om)[:, 0]

        def dphase(k):
            return float((ph_m[k, 0] - ph_o[k, 0] + 180) % 360 - 180)

        results[name] = {
            "ioc_code": code, "sensor": sensor, "hours_compared": int(both.sum()),
            "model_cell": [mla, mlo], "model_cell_distance_km": round(dkm, 2),
            "observed_range_m": round(float(o.max() - o.min()), 2),
            "rms_difference_total_m": round(float(np.sqrt(np.mean((m - o) ** 2))), 3),
            "rms_difference_tide_only_m": round(float(np.sqrt(np.mean((tide_m - tide_o) ** 2))), 3),
            "correlation": round(float(np.corrcoef(m, o)[0, 1]), 4),
            "M2_amplitude_m": {"gauge": round(float(amp_o[m2, 0]), 3), "model": round(float(amp_m[m2, 0]), 3)},
            "M2_phase_difference_deg": round(dphase(m2), 1),
            "S2_amplitude_m": {"gauge": round(float(amp_o[s2, 0]), 3), "model": round(float(amp_m[s2, 0]), 3)},
            "S2_phase_difference_deg": round(dphase(s2), 1),
        }
        panels.append((name, t[both], o, m, results[name]))
        print(name, json.dumps(results[name], indent=1))

    experiment.save_json(results, experiment.OUT_DIR / "real_gauges.json")

    fig, axes = plt.subplots(len(panels), 1, figsize=(12, 3.2 * len(panels)), constrained_layout=True)
    for ax, (name, t, o, m, r) in zip(np.atleast_1d(axes), panels):
        # show a complete week of data, the one with the biggest (spring) tides
        best, start = -1.0, 0
        for d in range(0, 358):
            w = (t >= 24 * d) & (t < 24 * (d + 7))
            if w.sum() == 24 * 7 and np.ptp(o[w]) > best:
                best, start = float(np.ptp(o[w])), 24 * d
        sel = (t >= start) & (t < start + 24 * 7)
        days = t[sel] / 24
        ax.plot(days, o[sel], color="#191919", lw=2, label="real tide gauge")
        ax.plot(days, m[sel], color="#257de0", lw=2, ls="--", label="AMM15 model (the project's 'truth')")
        ax.set_title(f"{name}: model vs gauge over 2025, RMS difference {r['rms_difference_total_m'] * 100:.0f} cm "
                     f"(tide range up to {r['observed_range_m']:.1f} m), correlation {r['correlation']:.3f}",
                     fontsize=10)
        ax.set_ylabel("sea level anomaly (m)")
        ax.set_xlabel("day of 2025")
        ax.grid(color="#e6e6e6")
    fig.legend(*np.atleast_1d(axes)[0].get_legend_handles_labels(), loc="outside upper center", ncol=2,
               frameon=False, fontsize=10)
    path = experiment.OUT_DIR / "figures" / "real_gauges.png"
    fig.savefig(path, dpi=120)
    print(f"saved {path}")


if __name__ == "__main__":
    main()
