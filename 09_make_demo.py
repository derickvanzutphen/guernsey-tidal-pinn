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

from tidepinn import data, experiment, harmonics
from tidepinn.geometry import gauge_layout
from tidepinn.train import load_model

LAYOUTS = {"random:25:0": "25 random gauges", "harbours": "5 island harbours"}
HOURS = 25
GIF_LAYOUT = "random:25:0"
STEP = 0.04            # m/s per int8 unit; covers +-5.08 m/s


def pack(u, v):
    """(T, N) u and v -> base64 of int8, ordered [t][cell][u, v]."""
    q = np.clip(np.rint(np.stack([u, v], axis=-1) / STEP), -127, 127).astype(np.int8)
    return base64.b64encode(q.tobytes()).decode("ascii")


RAMP = [(0, "#10213a"), (0.15, "#12406e"), (0.3, "#1663a6"), (0.5, "#2f8fd6"), (0.72, "#74b9ec"), (1, "#deeffc")]


def make_gif(td, t_start, panels, gauges, path, vmax=3.5):
    """panels: list of (title, u, v) with u, v (T, N). Dark maps matching docs/index.html."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list("tide", RAMP)
    cmap.set_bad("#4d473f")
    bg, ink, ink2 = "#0b121c", "#e8edf2", "#9aa7b4"
    ny, nx = td.ocean.shape

    def grid(vals):
        g = np.full((ny, nx), np.nan)
        g[td.rows, td.cols] = vals
        return g

    fig, axes = plt.subplots(1, len(panels), figsize=(4.0 * len(panels), 4.55), facecolor=bg)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.82, bottom=0.03, wspace=0.04)
    LON, LAT = np.meshgrid(td.lon, td.lat)
    s = 2
    glat, glon = td.cell_latlon(gauges)
    meshes, quivers = [], []
    for ax, (title, u, v) in zip(axes, panels):
        m = ax.pcolormesh(td.lon, td.lat, grid(np.hypot(u[0], v[0])), cmap=cmap, vmin=0, vmax=vmax, shading="auto")
        q = ax.quiver(LON[::s, ::s], LAT[::s, ::s], grid(u[0])[::s, ::s], grid(v[0])[::s, ::s],
                      color="white", alpha=0.85, scale=55, width=0.004, headwidth=3.5)
        ax.plot(glon, glat, "^", color="white", mec=bg, ms=5.5, mew=1)
        ax.set_title(title, color=ink, fontsize=11)
        ax.set_aspect(1 / np.cos(np.deg2rad(td.lat.mean())))
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        meshes.append(m); quivers.append(q)
    sup = fig.suptitle("", color=ink, fontsize=11.5, y=0.975)
    fig.text(0.5, 0.905, "Tidal currents through a spring tide. White triangles: the only inputs (sea level at "
             "25 gauges). Brighter = faster, up to 3.5+ m/s.", ha="center", color=ink2, fontsize=9)

    def update(k):
        for (title, u, v), m, q in zip(panels, meshes, quivers):
            m.set_array(grid(np.hypot(u[k], v[k])).ravel())
            q.set_UVC(grid(u[k])[::s, ::s], grid(v[k])[::s, ::s])
        when = np.datetime64(t_start) + np.timedelta64(k, "h")
        sup.set_text(f"{str(when).replace('T', ' ')[:16]} UTC (test period, never seen in training)")
        return meshes + quivers + [sup]

    anim = FuncAnimation(fig, update, frames=panels[0][1].shape[0], blit=False)
    anim.save(path, writer=PillowWriter(fps=4), dpi=80, savefig_kwargs={"facecolor": bg})
    plt.close(fig)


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
        best = min((k for k in res if k.startswith("classical")), key=lambda k: res[k]["vector_rmse_ms"])
        model, _ = load_model(experiment.OUT_DIR / tag / "pinn.pt")
        for method, coefs in (("pinn", experiment.pinn_coefs(model, td)),
                              ("classical", experiment.baseline_coefs(td, spec)[best])):
            _, u, v = experiment.coef_predictions(coefs, t, om)
            fields[f"{tag}/{method}"] = pack(u, v)
            errors[f"{tag}/{method}"] = rms(u, v)
            if spec == GIF_LAYOUT:
                gif[method] = (u, v)
        if spec == GIF_LAYOUT:
            gif["gauges"] = g
        glat, glon = td.cell_latlon(g)
        layouts[tag] = {"label": label, "gauges": [[round(float(a), 4), round(float(b), 4)] for a, b in zip(glat, glon)],
                        "test_rmse": {"pinn": round(res["PINN (physics-informed)"]["vector_rmse_ms"], 3),
                                      "classical": round(res[best]["vector_rmse_ms"], 3)}}

    out = {
        "start": t_start, "hours": HOURS, "step": STEP,
        "lat": [round(float(x), 5) for x in td.lat], "lon": [round(float(x), 5) for x in td.lon],
        "rows": td.rows.tolist(), "cols": td.cols.tolist(),
        "layouts": layouts, "fields": fields, "errors": errors,
    }
    path = Path("docs") / "demo_data.js"
    path.parent.mkdir(exist_ok=True)
    path.write_text("window.TIDE_DEMO = " + json.dumps(out, separators=(",", ":")) + ";\n")
    print(f"saved {path} ({path.stat().st_size / 1e6:.2f} MB), window starts {t_start} UTC")

    gif_path = experiment.OUT_DIR / "figures" / "demo.gif"
    make_gif(td, t_start, [("Ocean model (truth)", td.u[hrs], td.v[hrs]),
                           ("PINN", *gif["pinn"]), ("Classical method", *gif["classical"])],
             gif["gauges"], gif_path)
    print(f"saved {gif_path} ({gif_path.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
