"""Random array layouts for training a reconstruction network that sees many layouts."""

import numpy as np

from swgolo.functions import Nunits, TankRadius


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
