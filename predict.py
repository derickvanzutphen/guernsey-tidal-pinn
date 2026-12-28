#!/usr/bin/env python3
"""Predict the tide for any date: sea level and the current in each channel.

    python predict.py 2027-03-15                       # every hour of that day (UTC)
    python predict.py "2027-03-15 14:00" --hours 6     # six hours from 14:00
    python predict.py 2027-03-15 --at 49.47 -2.52      # any spot on the map (lat lon)

Needs only Python and numpy: the finished tide constants for the Channel Islands
are in outputs/tide.npz (average of the neural network and the grid solver).

Tide only: it knows nothing about wind or air pressure. Research project: do not
navigate with it.

For your own region (docs/ADAPT.md) the file is built from your data the first
time; --rebuild makes it again after retraining.
"""

import argparse

import numpy as np

from tidepinn import harmonics
from tidepinn.region import REGION, ROOT, points

TIDE_FILE = ROOT / REGION["out_dir"] / "tide.npz"
LAYOUT = "random:25:0"
COMPASS = "N NE E SE S SW W NW".split()


def build():
    """Turn the trained network and the grid solver into one small file of tide constants."""
    try:
        from tidepinn import data, experiment
        td = data.load()
    except ImportError as e:
        raise SystemExit(f"Building {TIDE_FILE.name} needs the full set-up: pip install -r requirements.txt ({e})")
    except FileNotFoundError:
        raise SystemExit("No data for this region yet. Run 00_download.py and 01_prepare_data.py (docs/ADAPT.md).")
    coefs = experiment.solver_coefs(td, LAYOUT, cache=experiment.solver_cache(LAYOUT))
    method = "grid solver"
    model_file = experiment.OUT_DIR / experiment.layout_tag(LAYOUT) / "pinn.pt"
    if model_file.exists():
        from tidepinn.train import load_model
        coefs = experiment.hybrid_coefs(experiment.pinn_coefs(load_model(model_file)[0], td), coefs)
        method = "average of neural network and grid solver"
    lat, lon = td.cell_latlon()
    h, u, v = (np.asarray(c, np.float32) for c in coefs)
    TIDE_FILE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(TIDE_FILE, h=h, u=u, v=v, lat=lat, lon=lon, t0=str(td.t0), method=method,
                        names=list(harmonics.CONSTITUENTS_DEG_PER_HOUR),
                        credit="Derived from E.U. Copernicus Marine Service Information, doi:10.48670/moi-00054")
    print(f"saved {TIDE_FILE} ({method})\n")


def load():
    if not TIDE_FILE.exists():
        build()
    with np.load(TIDE_FILE) as f:
        return {k: f[k] for k in f.files}


def nearest(tide, lat, lon):
    """Index of the closest sea square and its distance in km."""
    d = np.hypot(tide["lat"] - lat, (tide["lon"] - lon) * np.cos(np.deg2rad(lat))) * 111.32
    return int(d.argmin()), float(d.min())


def predict(tide, start, hours, cells):
    """Sea level (m) and current east and north (m/s) at `cells`, hourly from `start` (UTC)."""
    times = start + np.arange(hours) * np.timedelta64(1, "h")
    t = (times - np.datetime64(str(tide["t0"]))) / np.timedelta64(1, "h")
    om = harmonics.omegas_rad_per_hour([str(n) for n in tide["names"]])
    return (times, *(harmonics.predict(tide[k][:, cells], t, om) for k in "huv"))


def current(u, v):
    knots = np.hypot(u, v) * 1.94384
    return f"{knots:.1f} {COMPASS[int((np.degrees(np.arctan2(u, v)) + 22.5) % 360 // 45)]}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("date", help='UTC, e.g. 2027-03-15 or "2027-03-15 14:00"')
    ap.add_argument("--hours", type=int, default=24)
    ap.add_argument("--at", type=float, nargs=2, metavar=("LAT", "LON"), help="one spot instead of the named channels")
    ap.add_argument("--rebuild", action="store_true", help="remake the tide file from your own trained model")
    args = ap.parse_args()
    try:
        start = np.datetime64(args.date.strip().replace(" ", "T"), "h")
    except ValueError:
        ap.error(f"'{args.date}' is not a date: use YYYY-MM-DD, e.g. 2027-03-15")

    if args.rebuild:
        build()
    tide = load()

    spots = {f"{args.at[0]:.3f}, {args.at[1]:.3f}": args.at} if args.at else points("current_sites")
    if not spots:
        ap.error("this region has no named channels: use --at LAT LON")
    cells = []
    for name, (lat, lon) in spots.items():
        cell, km = nearest(tide, lat, lon)
        if km > 3:
            ap.error(f"{name} is {km:.0f} km from the nearest sea square on this map")
        cells.append(cell)

    port, where = next(iter(points("harbours").items()), (next(iter(spots)), next(iter(spots.values()))))
    times, h, u, v = predict(tide, start, args.hours, [nearest(tide, *where)[0], *cells])

    print(f"Tide only ({tide['method']}). Time in UTC. Level in metres above or below average at {port}.")
    print("Current in knots, with the direction the water is heading.\n")
    w = max(17, *(len(name) + 2 for name in spots))
    print(f"{'Time':<17}{'Level':>7}" + "".join(f"{name:>{w}}" for name in spots))
    for i, when in enumerate(times):
        row = f"{str(when).replace('T', ' ') + ':00':<17}{h[i, 0]:>+7.1f}"
        print(row + "".join(f"{current(u[i, j], v[i, j]):>{w}}" for j in range(1, len(spots) + 1)))


if __name__ == "__main__":
    main()
