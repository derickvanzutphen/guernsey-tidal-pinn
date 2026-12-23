#!/usr/bin/env python3
"""Step 0: download the ocean-model data for a region (free Copernicus Marine account).

    python 00_download.py                                  # the region in $TIDEPINN_REGION (default: Channel Islands)
    python 00_download.py --region regions/my_coast.json   # your own coast (see docs/ADAPT.md)
    python 00_download.py --print                          # show the commands, download nothing
    python 00_download.py --extra                          # also the region's extra boxes (e.g. "wide")

Uses the `copernicusmarine` command-line tool (pip install copernicusmarine, then
`copernicusmarine login` once). Downloads, for each year in the region file:
hourly sea level (zos), hourly depth-averaged currents (ubar, vbar), and once the
water depth and land mask, from the 1.5 km AMM15 model of the North-West European
Shelf. Files that already exist are skipped. About 100-300 MB per year for a
box like the Channel Islands one.
"""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from tidepinn.region import REGION_FILE, load  # noqa: E402

SSH = "cmems_mod_nws_phy-ssh_anfc_1.5km-2D_PT1H-i"
CUR = "cmems_mod_nws_phy-cur_anfc_1.5km-3D_PT1H-i"
STATIC = "cmems_mod_nws_phy_anfc_1.5km_static"
# AMM15 covers roughly this box (the North-West European Shelf); outside it there is no data.
AMM15_LON, AMM15_LAT = (-20.0, 13.0), (44.0, 63.5)
FIRST_DAY = "2024-11-15"   # depth-averaged currents in this product start here


def commands(box: dict, years: dict, out: Path) -> list[tuple[Path, list[str]]]:
    b = ["-x", str(box["lon_min"]), "-X", str(box["lon_max"]), "-y", str(box["lat_min"]), "-Y", str(box["lat_max"])]
    cmds = []
    for year, (t0, t1) in years.items():
        cmds.append((out / f"amm15_sea_level_{year}.nc",
                     ["copernicusmarine", "subset", "-i", SSH, "-v", "zos", *b, "-t", t0, "-T", t1,
                      "-o", str(out), "-f", f"amm15_sea_level_{year}.nc"]))
        cmds.append((out / f"amm15_currents_{year}.nc",
                     ["copernicusmarine", "subset", "-i", CUR, "-v", "ubar", "-v", "vbar", *b, "-t", t0, "-T", t1,
                      "-o", str(out), "-f", f"amm15_currents_{year}.nc"]))
    cmds.append((out / "amm15_statics.nc",
                 ["copernicusmarine", "subset", "-i", STATIC, "-v", "deptho", "-v", "mask", *b,
                  "-o", str(out), "-f", "amm15_statics.nc"]))
    return cmds


def check_box(name: str, box: dict, years: dict) -> None:
    if not (box["lon_min"] < box["lon_max"] and box["lat_min"] < box["lat_max"]):
        raise SystemExit(f"{name}: box minimum must be below maximum")
    inside = (AMM15_LON[0] <= box["lon_min"] and box["lon_max"] <= AMM15_LON[1]
              and AMM15_LAT[0] <= box["lat_min"] and box["lat_max"] <= AMM15_LAT[1])
    if not inside:
        print(f"WARNING {name}: the box is (partly) outside the AMM15 model area, roughly "
              f"{AMM15_LAT[0]}-{AMM15_LAT[1]} N, {-AMM15_LON[0]} W-{AMM15_LON[1]} E. See docs/ADAPT.md for other data.")
    if any(t0 < FIRST_DAY for t0, _ in years.values()):
        print(f"WARNING {name}: depth-averaged currents start on {FIRST_DAY}; earlier dates will fail.")
    area = (box["lon_max"] - box["lon_min"]) * (box["lat_max"] - box["lat_min"])
    if area > 1.5:
        print(f"WARNING {name}: a big box ({area:.1f} square degrees) makes training slow; "
              "the Channel Islands box is 0.7.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--region", help=f"region file (default: {REGION_FILE.relative_to(ROOT)})")
    ap.add_argument("--extra", action="store_true", help="also download the region's extra boxes")
    ap.add_argument("--print", dest="print_only", action="store_true", help="print the commands only")
    args = ap.parse_args()
    reg = load(args.region) if args.region else load()

    boxes = [("main box", reg["box"], reg["years"], ROOT / reg.get("data_dir", "data"))]
    if args.extra:
        boxes += [(f"extra box '{k}'", e["box"], e.get("years", reg["years"]), ROOT / e["data_dir"])
                  for k, e in reg.get("extra_boxes", {}).items()]
    todo = []
    for name, box, years, out in boxes:
        check_box(name, box, years)
        todo += [(f, c) for f, c in commands(box, years, out) if not f.exists()]
    print(f"{reg['name']}: {len(todo)} file(s) to download")
    if not todo:
        return
    if args.print_only:
        for _, c in todo:
            print(" ".join(c))
        return
    if not shutil.which("copernicusmarine"):
        raise SystemExit("copernicusmarine not found: pip install copernicusmarine, then copernicusmarine login")
    for f, c in todo:
        f.parent.mkdir(parents=True, exist_ok=True)
        print(f"-> {f.relative_to(ROOT)}", flush=True)
        r = subprocess.run(c)
        if r.returncode:
            raise SystemExit(f"download failed ({f.name}); run `copernicusmarine login` if you have not, then retry")
    print("done. Next: python 01_prepare_data.py --data-dir " + str(boxes[0][3].relative_to(ROOT)))


if __name__ == "__main__":
    main()
