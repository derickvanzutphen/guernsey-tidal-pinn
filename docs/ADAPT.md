# Use it for your own coast

You need one small JSON file and a free [Copernicus Marine](https://data.marine.copernicus.eu)
account. No code changes. It works out of the box anywhere on the **North-West European
Shelf** (UK, Ireland, Channel, North Sea, Brittany: about 44–63.5° N, 20° W–13° E), because
that is what the 1.5 km AMM15 model covers. For other seas, see the last section.

## 1. Describe your region

```bash
cp regions/pentland_firth.json regions/my_coast.json
```

| Key | What it is | Needed? |
|---|---|---|
| `name` | any text | yes |
| `box` | map limits in degrees; about 1° × 0.7° is a good size | yes |
| `years` | dates to download; **2025 must be the full year** (train Jan–Sep, test Oct–Dec) | yes |
| `data_dir` | where the downloads go, e.g. `data/my_coast` | yes, so it does not mix with other regions |
| `harbours` | `"Name": [lat, lon]`, the pretend tide gauges | for the `harbours` layout |
| `current_sites` | channels whose peak speed you want checked | optional |
| `timeseries_site` | which of those gets the time-series figure | optional |
| `places` | labels for the maps | optional |

Positions can be approximate: each one snaps to the nearest sea cell of the model.

## 2. Run it

```bash
export TIDEPINN_REGION=regions/my_coast.json    # Windows PowerShell: $env:TIDEPINN_REGION="regions/my_coast.json"
copernicusmarine login                          # once
python 00_download.py                           # a few minutes, 100-300 MB
python 01_prepare_data.py
python 02_run_baselines.py --layouts harbours random:25:0    # simple methods + grid solver: about a minute
python 03_train_pinn.py --layout random:25:0                 # the PINN: about an hour on a laptop CPU
python 04_evaluate.py
python tools/fetch_coastline.py                              # a real coastline for the maps (OpenStreetMap)
python 05_make_figures.py --layout random:25:0
```

**Predict any date** once steps 00 and 01 are done. No training is needed: without a trained network it uses the grid solver.

```bash
python predict.py 2027-03-15 --at 58.72 -3.10      # your own lat lon
```

Results go to `outputs/my_coast/`, never over the published ones. **Start with step 02**: the
grid solver gives you a current map in under a minute, before you train anything.

`random:25:0` means 25 random gauges, random seed 0. For your real gauge positions, put them in
`harbours`, or write them out: `--layouts "pt:58.61:-3.55+pt:58.96:-3.30"`.

## 3. What to expect

The settings (physics weights, sea-bed friction) were tuned around the Channel Islands, where the
tide is large and the water about 50 m deep. They are a starting point, not a guarantee. On the Pentland Firth, untuned,
the grid solver scores 0.45 m/s with 25 gauges (no current at all: 0.79). Always
look at the score in `outputs/<region>/results.md` before trusting a map, and compare it
with the "no current at all" reference line.

## Other seas

Write three NetCDF files into your `data_dir` with these names and variables, and everything
from step 01 on works the same:

- `amm15_sea_level_2025.nc`: `zos(time, latitude, longitude)`, metres
- `amm15_currents_2025.nc`: `ubar` and `vbar`, **depth-averaged** currents, m/s
- `amm15_statics.nc`: `deptho(latitude, longitude)`, water depth in metres

All on the same regular, ascending latitude/longitude grid, hourly, covering all of 2025, with NaN on land.
