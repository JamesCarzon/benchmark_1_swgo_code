"""Random array layouts for training a reconstruction network that sees many layouts."""

from pathlib import Path

import numpy as np

from swgolo import config
from swgolo.functions import Nunits, TankRadius

# Named starting layouts, relative to the assets directory.
START_LAYOUTS = {
    "rings": "layouts/swgolo_nn/Layout_rings.txt",    # centralized: SWGOLO's training rings, within 1 km
    "hex2km": "layouts/swgolo_nn/Layout_hex2km.txt",  # uniform: hexagonal grid filling a 2 km disk
    "l1000": "layouts/swgolo_nn/Layout_1000.txt",     # irregular: SWGOLO's clustered layout, out to 3 km
}


def start_layout_path(name):
    """Path of a named starting layout (see START_LAYOUTS), or name itself if it is a file."""
    if name in START_LAYOUTS:
        return config.ASSETS_DIR / START_LAYOUTS[name]
    if Path(name).is_file():
        return Path(name)
    raise ValueError(f"unknown starting layout {name!r}; expected one of {sorted(START_LAYOUTS)} or a file")


def random_disk_layout(rng, n=Nunits, radius=2000.0, min_dist=2 * TankRadius, max_tries=100_000):
    """Place n units uniformly at random in a disk of the given radius [m].

    Units are placed one at a time; a draw closer than min_dist to a unit already placed
    is rejected and redrawn. Uses only ``rng`` (a ``numpy.random.Generator``), so it
    leaves numpy's and torch's global random streams untouched.

    Returns float32 arrays x, y of length n.
    """
    pts = np.empty((n, 2))
    placed, tries = 0, 0
    while placed < n:
        tries += 1
        if tries > max_tries:
            raise RuntimeError(f"could not place {n} units {min_dist} m apart in radius {radius} m")
        r = radius * np.sqrt(rng.random())
        phi = 2 * np.pi * rng.random()
        p = (r * np.cos(phi), r * np.sin(phi))
        if placed and np.min(np.hypot(pts[:placed, 0] - p[0], pts[:placed, 1] - p[1])) < min_dist:
            continue
        pts[placed] = p
        placed += 1
    return pts[:, 0].astype(np.float32), pts[:, 1].astype(np.float32)


def hex_disk_layout(n=Nunits, radius=2000.0):
    """The n points of a hexagonal grid nearest the centre, scaled so the farthest
    is at the given radius [m]. Ties in distance are broken by angle, so the result
    is deterministic. Returns float32 arrays x, y."""
    k = int(np.ceil(np.sqrt(n))) + 3
    i, j = np.meshgrid(np.arange(-k, k + 1), np.arange(-k, k + 1))
    px = (i + 0.5 * j).ravel()
    py = (np.sqrt(3) / 2 * j).ravel()
    r = np.hypot(px, py)
    order = np.lexsort((np.round(np.arctan2(py, px), 9), np.round(r, 9)))[:n]
    scale = radius / r[order].max()
    return (px[order] * scale).astype(np.float32), (py[order] * scale).astype(np.float32)
