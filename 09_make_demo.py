#!/usr/bin/env python3
"""Step 9: data for the interactive web demo (docs/index.html).

    python 09_make_demo.py

Picks the 25 hours of strongest flow (a spring tide) in the test period and
writes docs/demo_data.js: the true currents and the PINN and classical
predictions for two gauge layouts, packed as base64 int8 (0.04 m/s steps).
Open docs/index.html in a browser, or serve docs/ with GitHub Pages.
Also writes outputs/figures/demo.gif, a small animated version for the README.
"""

import base64
import json
from pathlib import Path

import numpy as np

from tidepinn import coast, data, experiment, harmonics
from tidepinn.constants import CURRENT_SITES
from tidepinn.geometry import gauge_layout, nearest_ocean_cell
from tidepinn.region import points
from tidepinn.train import load_model

LAYOUTS = {"random:25:0": "25 gauges", "harbours": "5 island harbours"}
HOURS = 25
GIF_LAYOUT = "random:25:0"
STEP = 0.04            # m/s per int8 unit; covers +-5.08 m/s


def pack(u, v):
    """(T, N) u and v -> base64 of int8, ordered [t][cell][u, v]."""
    q = np.clip(np.rint(np.stack([u, v], axis=-1) / STEP), -127, 127).astype(np.int8)
    return base64.b64encode(q.tobytes()).decode("ascii")


RAMP = [(0, "#f3f9fb"), (0.12, "#d3e7f0"), (0.3, "#98c5dd"), (0.52, "#4f95c0"), (0.76, "#1f639a"), (1, "#0c3560")]
INK, INK2 = "#13263a", "#53677a"


def make_gif(td, t_start, panels, gauges, path, vmax=3.5):
    """panels: list of (title, u, v) with u, v (T, N). Chart-style maps matching docs/index.html:
    each streak is the path the water really covers in the last 50 minutes."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    from matplotlib.collections import LineCollection
    from matplotlib.colors import LinearSegmentedColormap
    from scipy.ndimage import map_coordinates

    cmap = LinearSegmentedColormap.from_list("tide", RAMP)
    ny, nx = td.ocean.shape
    dx, dy = td.lon[1] - td.lon[0], td.lat[1] - td.lat[0]
    extent = (td.lon[0] - dx / 2, td.lon[-1] + dx / 2, td.lat[0] - dy / 2, td.lat[-1] + dy / 2)
    km = np.array([111.32 * np.cos(np.deg2rad(td.lat.mean())) * dx, 111.32 * dy])      # one cell, km

    def grid(vals):
        g = np.full((ny, nx), np.nan)
        g[td.rows, td.cols] = vals
        return coast.fill_land(g)

    frames, sub, tail = 2 * (panels[0][1].shape[0] - 1), 3, 5      # half-hour frames, 10-minute steps
    fig, axes = plt.subplots(1, len(panels), figsize=(4.1 * len(panels), 5.05), facecolor="white")
    fig.subplots_adjust(left=0.008, right=0.992, top=0.83, bottom=0.075, wspace=0.03)
    glat, glon = td.cell_latlon(gauges)
    rng = np.random.default_rng(0)
    state = []
    for ax, (title, u, v) in zip(axes, panels):
        U, V = (np.stack([grid(x) for x in f]) for f in (u, v))
        im = ax.imshow(np.zeros((ny, nx)), origin="lower", extent=extent, cmap=cmap, vmin=0, vmax=vmax,
                       interpolation="bicubic", zorder=0)
        lines = LineCollection([], linewidths=0.75, capstyle="round", zorder=1)
        ax.add_collection(lines)
        coast.draw(ax, td.lon, td.lat, zorder=2)
        ax.plot(glon, glat, "o", color="#a8246e", mec="white", ms=5.5, mew=1.1, zorder=3)
        ax.set_title(title, color=INK, fontsize=12.5, pad=6)
        ax.set_aspect(1 / np.cos(np.deg2rad(td.lat.mean())))
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color(INK); sp.set_linewidth(0.8)
        pos = rng.uniform((0, 0), (nx - 1, ny - 1), (750, 2))
        state.append({"U": U, "V": V, "im": im, "lines": lines, "age": rng.integers(0, 60, 750),
                      "trail": np.repeat(pos[None], tail + 1, axis=0)})
    sup = fig.suptitle("", color=INK, fontsize=12.5, y=0.975)
    fig.text(0.5, 0.022, "Darker = faster, up to 3.5 m/s (7 knots). Pink dots: the tide gauges, the only input "
             "to the two maps on the right.", ha="center", color=INK2, fontsize=10.5)

    def flow(s, hour, p):
        xy = [np.full(len(p), hour), p[:, 1], p[:, 0]]
        return np.stack([map_coordinates(s[c], xy, order=1, mode="nearest") for c in "UV"], axis=1)

    def advance(s, hour):
        for _ in range(sub):
            p = s["trail"][-1]
            p = p + flow(s, hour, p) * 600 / 1000 / km
            s["trail"] = np.concatenate([s["trail"][1:], p[None]])
            s["age"] += 1
            dead = (s["age"] > 60) | (p < 0).any(1) | (p > (nx - 1, ny - 1)).any(1)
            s["trail"][:, dead] = rng.uniform((0, 0), (nx - 1, ny - 1), (int(dead.sum()), 2))
            s["age"][dead] = 0

    def update(k):
        hour = k / 2
        i, w = int(hour), hour % 1
        for s in state:
            u, v = ((1 - w) * s[c][i] + w * s[c][min(i + 1, len(s[c]) - 1)] for c in "UV")
            s["im"].set_data(np.hypot(u, v))
            advance(s, hour)
            s["lines"].set_segments(list((s["trail"] * (dx, dy) + (td.lon[0], td.lat[0])).transpose(1, 0, 2)))
            fast = np.hypot(*flow(s, hour, s["trail"][-1]).T) > 1.5
            s["lines"].set_color(np.where(fast[:, None], [[1, 1, 1, 0.85]], [[0.07, 0.15, 0.23, 0.6]]))
        when = np.datetime64(t_start) + np.timedelta64(int(hour * 60), "m")
        sup.set_text(f"{when.item():%-d %B %Y, %H:%M} UTC")
        return []

    for s in state:                                               # full-length streaks from frame one
        advance(s, 0.0), advance(s, 0.0)
    anim = FuncAnimation(fig, update, frames=frames, init_func=lambda: [], blit=False)
    anim.save(path, writer=PillowWriter(fps=8), dpi=72, savefig_kwargs={"facecolor": "white"})
    plt.close(fig)

    from PIL import Image                                         # one shared 48-colour palette: a third of the size
    with Image.open(path) as im:
        shots = []
        for k in range(im.n_frames):
            im.seek(k)
            shots.append(im.convert("RGB"))
    pal = shots[len(shots) // 4].quantize(44, method=Image.Quantize.MEDIANCUT)
    must = [int(c[i:i + 2], 16) for c in ("#a8246e", coast.LAND, "#ffffff", INK) for i in (1, 3, 5)]
    pal.putpalette(pal.getpalette()[:44 * 3] + must)              # small marks would lose their colour otherwise
    shots = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in shots]
    shots[0].save(path, save_all=True, append_images=shots[1:], duration=125, loop=0, optimize=True)


def results_table():
    """Current error (m/s) of every published layout, for the chart on the page."""
    names = {"harbours": "5 island harbours", "random-10-s0": "10 gauges", "random-25-s0": "25 gauges, set A",
             "random-25-s1": "25 gauges, set B", "random-25-s2": "25 gauges, set C", "random-50-s0": "50 gauges"}
    rows = []
    for tag, label in names.items():
        f = experiment.OUT_DIR / tag / "metrics.json"
        if not f.exists():
            continue
        res = {k: v["vector_rmse_ms"] for k, v in json.loads(f.read_text()).items()
               if isinstance(v, dict) and v.get("vector_rmse_ms") is not None}
        rows.append({"label": label, "simple": min(v for k, v in res.items() if k.startswith("classical")),
                     "classical": res[experiment.SOLVER], "pinn": res[experiment.PINN], "mean": res[experiment.HYBRID]})
    return [{k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()} for r in rows]


def main():
    td = data.load()
    om = harmonics.omegas_rad_per_hour()
    _, test = td.time_split(experiment.DEFAULT_SPLIT)
    idx = np.where(test)[0]
    speed = np.hypot(td.u[idx], td.v[idx]).mean(axis=1)
    run = np.convolve(speed, np.ones(HOURS), mode="valid")       # mean speed of each 25-h window
    start = idx[int(np.argmax(run))]
    hrs = np.arange(start, start + HOURS)
    t = td.t_hours[hrs]
    t_start = str(np.datetime64(td.t0) + np.timedelta64(int(t[0]), "h"))

    def rms(u, v):
        return [round(float(x), 3) for x in np.sqrt(((u - td.u[hrs]) ** 2 + (v - td.v[hrs]) ** 2).mean(axis=1))]

    fields = {"truth": pack(td.u[hrs], td.v[hrs])}
    errors, layouts, gif = {}, {}, {}
    for spec, label in LAYOUTS.items():
        tag = experiment.layout_tag(spec)
        g, _ = gauge_layout(td, spec)
        res = json.loads((experiment.OUT_DIR / tag / "metrics.json").read_text())
        model, _ = load_model(experiment.OUT_DIR / tag / "pinn.pt")
        for method, coefs in (("pinn", experiment.pinn_coefs(model, td)),
                              ("classical", experiment.solver_coefs(td, spec, cache=experiment.solver_cache(spec)))):
            _, u, v = experiment.coef_predictions(coefs, t, om)
            fields[f"{tag}/{method}"] = pack(u, v)
            errors[f"{tag}/{method}"] = rms(u, v)
            if spec == GIF_LAYOUT:
                gif[method] = (u, v)
        if spec == GIF_LAYOUT:
            gif["gauges"] = g
        glat, glon = td.cell_latlon(g)
        layouts[tag] = {"label": label,
                        "gauges": [[round(float(a), 4), round(float(b), 4)] for a, b in zip(glat, glon)]}

    port, where = next(iter(points("harbours").items()))
    out = {
        "start": t_start, "hours": HOURS, "step": STEP,
        "lat": [round(float(x), 5) for x in td.lat], "lon": [round(float(x), 5) for x in td.lon],
        "rows": td.rows.tolist(), "cols": td.cols.tolist(),
        "layouts": layouts, "fields": fields, "errors": errors, "results": results_table(),
        "level": {"name": port, "m": [round(float(x), 2) for x in td.h[hrs, nearest_ocean_cell(td, *where)]]},
        "sites": [[k, *map(float, ll)] for k, ll in CURRENT_SITES.items()],
        "coast": [[[round(x, 4), round(y, 4)] for x, y in ring.tolist()] for ring in coast.outlines()],
    }
    path = Path("docs") / "demo_data.js"
    path.parent.mkdir(exist_ok=True)
    path.write_text("window.TIDE_DEMO = " + json.dumps(out, separators=(",", ":")) + ";\n")
    print(f"saved {path} ({path.stat().st_size / 1e6:.2f} MB), window starts {t_start} UTC")

    gif_path = experiment.OUT_DIR / "figures" / "demo.gif"
    make_gif(td, t_start, [("Ocean model (the answer)", td.u[hrs], td.v[hrs]),
                           ("Neural network (PINN)", *gif["pinn"]), ("Classical grid solver", *gif["classical"])],
             gif["gauges"], gif_path)
    print(f"saved {gif_path} ({gif_path.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
