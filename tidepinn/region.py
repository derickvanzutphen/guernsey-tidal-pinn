"""The study region: one JSON file with the map box, harbours, channels and labels.

The active region is the file named by the environment variable TIDEPINN_REGION
(default: regions/channel_islands.json, the published study). To use your own
coast, copy that file, edit it, and set TIDEPINN_REGION=regions/<yours>.json
(see docs/ADAPT.md). Everything else in the pipeline is region-independent.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_FILE = ROOT / "regions" / "channel_islands.json"
REGION_FILE = Path(os.environ.get("TIDEPINN_REGION") or DEFAULT_FILE)
if not REGION_FILE.is_absolute():
    REGION_FILE = ROOT / REGION_FILE


def load(path: str | Path = REGION_FILE) -> dict:
    path = Path(path)
    if not path.is_absolute() and not path.exists():
        path = ROOT / path
    reg = json.loads(path.read_text())
    for key in ("name", "box", "years"):
        if key not in reg:
            raise ValueError(f"{path}: missing '{key}'")
    reg.setdefault("data_dir", "data")
    # results of the published study go to outputs/; any other region to outputs/<file name>
    reg.setdefault("out_dir", "outputs" if path.resolve() == DEFAULT_FILE.resolve() else f"outputs/{path.stem}")
    for key in ("harbours", "current_sites", "places", "real_gauges", "extra_boxes"):
        reg.setdefault(key, {})
    return reg


REGION = load()


def points(key: str) -> dict[str, tuple[float, float]]:
    """Named (lat, lon) points of the active region, e.g. points("harbours")."""
    return {k: (float(v[0]), float(v[1])) for k, v in REGION[key].items()}
