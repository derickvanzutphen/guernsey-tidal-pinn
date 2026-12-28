#!/usr/bin/env python3
"""Download a real coastline for the active region, for drawing maps.

    python tools/fetch_coastline.py                                          # the Channel Islands
    TIDEPINN_REGION=regions/pentland_firth.json python tools/fetch_coastline.py

Asks OpenStreetMap (Overpass API) for the coastline in the region's box, joins
the pieces into closed land outlines, simplifies them to about 35 m and writes
regions/coast/<name>.json. The maps use it only to draw the land: the physics
and the scores still use the ocean model's own grid.

Coastline (c) OpenStreetMap contributors, Open Database Licence (ODbL).
"""

from __future__ import annotations

import json
import sys
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tidepinn import coast, region  # noqa: E402

SERVERS = ("https://overpass-api.de/api/interpreter", "https://overpass.kumi.systems/api/interpreter")
PAD = 0.04            # degrees drawn beyond the data box, so the map edge is never bare
TOLERANCE_M = 35.0
MIN_AREA_KM2 = 0.005


def download(box):
    x0, y0, x1, y1 = box
    query = f'[out:json][timeout:90];way["natural"="coastline"]({y0},{x0},{y1},{x1});out geom;'
    body = urllib.parse.urlencode({"data": query}).encode()
    for url in SERVERS:
        try:
            req = urllib.request.Request(url, body, {"User-Agent": "tidepinn-coastline/1.0"})
            with urllib.request.urlopen(req, timeout=100) as r:
                ways = json.load(r)["elements"]
            return [[(p["lon"], p["lat"]) for p in w["geometry"]] for w in ways]
        except (OSError, ValueError, KeyError) as e:
            print(f"{url}: {e}")
    raise SystemExit("no coastline server answered; try again in a few minutes")


def join(ways):
    """Chain ways end to start. Returns (closed rings, open chains)."""
    rings = [w for w in ways if w[0] == w[-1]]
    todo = {w[0]: w for w in ways if w[0] != w[-1]}
    ends = {w[-1] for w in todo.values()}
    chains = []
    for start in sorted(todo, key=lambda p: p in ends):      # true starts first, then loops
        if start not in todo:
            continue
        line = list(todo.pop(start))
        while line[-1] in todo:
            line += todo.pop(line[-1])[1:]
        (rings if line[0] == line[-1] else chains).append(line)
    return rings, chains


def _cross(p, q, box):
    """Parameters (enter, leave) of segment p-q inside the box, or None (Liang-Barsky)."""
    t0, t1 = 0.0, 1.0
    for a, d, lo, hi in ((p[0], q[0] - p[0], box[0], box[2]), (p[1], q[1] - p[1], box[1], box[3])):
        if d == 0:
            if not lo <= a <= hi:
                return None
            continue
        r = sorted(((lo - a) / d, (hi - a) / d))
        t0, t1 = max(t0, r[0]), min(t1, r[1])
    return (t0, t1) if t0 < t1 else None


def _edge_position(p, box):
    """Distance anticlockwise round the box edge from its south-west corner."""
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    near = min((abs(p[1] - y0), p[0] - x0), (abs(p[0] - x1), w + p[1] - y0),
               (abs(p[1] - y1), w + h + x1 - p[0]), (abs(p[0] - x0), 2 * w + h + y1 - p[1]))
    return near[1]


def clip(rings, chains, box):
    """Land polygons inside the box. OpenStreetMap coastlines keep land on their left, so a
    coast that leaves the box is closed by walking anticlockwise round the edge."""
    x0, y0, x1, y1 = box
    inside = lambda p: x0 <= p[0] <= x1 and y0 <= p[1] <= y1
    done, pieces = [], []
    for line, closed in [(r, True) for r in rings] + [(c, False) for c in chains]:
        if all(map(inside, line)):
            if closed:
                done.append(line)
            continue
        if closed:                                           # start the walk outside the box
            k = next(i for i, p in enumerate(line) if not inside(p))
            line = line[k:-1] + line[:k + 1]
        cur = []
        for p, q in zip(line, line[1:]):
            t = _cross(p, q, box)
            if t is None:
                continue
            at = lambda s: (p[0] + s * (q[0] - p[0]), p[1] + s * (q[1] - p[1]))
            if not cur:
                cur = [at(t[0])]
            cur.append(at(t[1]))
            if t[1] < 1:
                pieces.append(cur)
                cur = []
    w, h = x1 - x0, y1 - y0
    total = 2 * (w + h)
    corners = [(w, (x1, y0)), (w + h, (x1, y1)), (2 * w + h, (x0, y1)), (total, (x0, y0))]
    while pieces:
        poly = list(pieces.pop(0))
        first = _edge_position(poly[0], box)
        while True:
            here = _edge_position(poly[-1], box)
            gap = lambda s: (s - here) % total
            nxt = min(range(len(pieces)), key=lambda i: gap(_edge_position(pieces[i][0], box)), default=None)
            stop = gap(first)
            joins = nxt is not None and gap(_edge_position(pieces[nxt][0], box)) < stop
            if joins:
                stop = gap(_edge_position(pieces[nxt][0], box))
            poly += [c for g, c in sorted((gap(s), c) for s, c in corners) if 0 < g < stop]
            if not joins:
                break
            poly += pieces.pop(nxt)
        done.append(poly + [poly[0]])
    return done


def simplify(pts, tol):
    """Douglas-Peucker on an (n, 2) array in metres; returns the indices kept."""
    keep, stack = {0, len(pts) - 1}, [(0, len(pts) - 1)]
    while stack:
        a, b = stack.pop()
        if b - a < 2:
            continue
        d, rel = pts[b] - pts[a], pts[a + 1:b] - pts[a]
        n = np.hypot(*d)
        dist = np.hypot(*rel.T) if n == 0 else np.abs(d[0] * rel[:, 1] - d[1] * rel[:, 0]) / n
        k = int(dist.argmax())
        if dist[k] > tol:
            k += a + 1
            keep.add(k)
            stack += [(a, k), (k, b)]
    return sorted(keep)


def main():
    b = region.REGION["box"]
    box = (b["lon_min"] - PAD, b["lat_min"] - PAD, b["lon_max"] + PAD, b["lat_max"] + PAD)
    ways = download((box[0] - 0.05, box[1] - 0.05, box[2] + 0.05, box[3] + 0.05))
    scale = 111_320 * np.array([np.cos(np.deg2rad((box[1] + box[3]) / 2)), 1.0])
    out = []
    for poly in clip(*join(ways), box):
        ll = np.array(poly)
        m = (ll - ll[0]) * scale
        area = abs(np.sum(m[:-1, 0] * m[1:, 1] - m[1:, 0] * m[:-1, 1])) / 2e6
        if area < MIN_AREA_KM2:
            continue
        ll = ll[simplify(m, TOLERANCE_M)]
        if len(ll) >= 4:
            out.append((area, ll.round(5).tolist()))
    out.sort(key=lambda a: -a[0])
    path = coast.path()
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps({"source": "(c) OpenStreetMap contributors, ODbL, https://www.openstreetmap.org/copyright",
                                "land": [r for _, r in out]}, separators=(",", ":")) + "\n")
    print(f"saved {path}: {len(out)} land outlines, {sum(len(r) for _, r in out)} points, "
          f"largest {out[0][0]:.1f} km2" if out else "no land in this box")


if __name__ == "__main__":
    main()
