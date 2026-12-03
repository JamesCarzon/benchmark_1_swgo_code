# Vendored from SWGOLO (github.com/tdorigo/SWGOLO), branch feature/benchmark_v2,
# commit 0c7dca7, swgo_benchmark_v2/; author Federico Nardi; CC0 1.0.
"""Core-region samplers and differentiable coverage for the SWGO benchmark.

This file is deliberately independent of the atmospheric surrogate.
Units: coordinates and R in meters; the returned importance weights in m^2.
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np
import torch


def sample_union_disks(layout_xy_m: np.ndarray, events: int,
                       radius_m: float = 2000.0,
                       rng: Optional[np.random.Generator] = None,
                       chunk_size: int = 512):
    """Sample shower cores exactly within the union of radius-R detector disks.

    Proposal: choose a detector uniformly, then sample uniformly inside its disk.
    A point belonging to k disks has probability density
        q(x) = k / (N_det * pi * R**2).
    Its area-integration importance weight is 1/q(x).

    Returns (cores[N,2], area_weights[N], multiplicity[N]).
    `mean(area_weights)` is an unbiased Monte Carlo estimate of union area.
    These weights are *not* factors to multiply detector particle counts by.
    """
    centers = np.asarray(layout_xy_m, dtype=np.float64)
    if centers.ndim != 2 or centers.shape[1] != 2 or centers.shape[0] == 0:
        raise ValueError("layout_xy_m must have shape (N_det, 2), N_det >= 1")
    if events <= 0 or radius_m <= 0 or chunk_size <= 0:
        raise ValueError("events, radius_m and chunk_size must be positive")
    rng = rng if rng is not None else np.random.default_rng()
    n_det = len(centers)
    indices = rng.integers(n_det, size=events)
    radius = radius_m * np.sqrt(rng.random(events))
    azimuth = 2.0 * math.pi * rng.random(events)
    core_xy = centers[indices] + np.column_stack([radius*np.cos(azimuth),
                                                  radius*np.sin(azimuth)])
    multiplicity = np.empty(events, dtype=np.int32)
    r2 = radius_m ** 2
    for start in range(0, events, chunk_size):
        end = min(start + chunk_size, events)
        dx = core_xy[start:end, None, :] - centers[None, :, :]
        counts = np.count_nonzero(np.sum(dx*dx, axis=-1) <= r2*(1+1e-12), axis=1)
        if np.any(counts < 1):
            raise RuntimeError("Internal error: generated core not in any disk")
        multiplicity[start:end] = counts
    weights = (n_det * math.pi * r2) / multiplicity.astype(np.float64)
    return core_xy, weights, multiplicity


def sample_bbox(layout_xy_m: np.ndarray, events: int,
                padding_m: float, rng: Optional[np.random.Generator] = None):
    """Legacy rectangular envelope, with uniform area weights."""
    centers = np.asarray(layout_xy_m, dtype=np.float64)
    if centers.ndim != 2 or centers.shape[1] != 2 or centers.shape[0] == 0:
        raise ValueError("layout_xy_m must have shape (N_det,2)")
    if events <= 0 or padding_m < 0:
        raise ValueError("events positive and padding_m nonnegative required")
    lo = centers.min(axis=0) - padding_m
    hi = centers.max(axis=0) + padding_m
    if np.any(hi <= lo):
        raise ValueError("Bounding box has zero area; increase padding")
    rng = rng if rng is not None else np.random.default_rng()
    xy = rng.uniform(lo, hi, size=(events, 2))
    area_m2 = float(np.prod(hi-lo))
    return xy, np.full(events, area_m2, dtype=np.float64)


def soft_union_coverage(core_xy_m, layout_xy_m, radius_m: float = 2000.0,
                        width_m: float = 30.0):
    """Differentiable approximation to membership in union of detector disks.

    Use on a *fixed, layout-independent* proposal pool of core positions
    when optimizing tank coordinates. The width controls edge smoothing.
    Returns tensor with one coverage probability per core, shape (events,).
    """
    if radius_m <= 0 or width_m <= 0:
        raise ValueError("radius_m and width_m must be positive")
    xy = torch.as_tensor(layout_xy_m)
    if not torch.is_floating_point(xy):
        xy = xy.to(torch.float64)
    cores = torch.as_tensor(core_xy_m, dtype=xy.dtype, device=xy.device)
    if xy.ndim != 2 or xy.shape[1] != 2 or cores.ndim != 2 or cores.shape[1] != 2:
        raise ValueError("layout and cores must have (N,2) shape")
    if xy.shape[0] == 0:
        raise ValueError("No detectors")
    squared_distance = ((cores[:, None, :] - xy[None, :, :])**2).sum(-1)
    s = torch.sigmoid((radius_m**2 - squared_distance)/(2*radius_m*width_m))
    # prod(1-s) in log space, avoiding log(0) while retaining autograd.
    clip = 1 - (1e-12 if xy.dtype == torch.float64 else 1e-6)
    s = s.clamp(max=clip)
    return -torch.expm1(torch.log1p(-s).sum(dim=1))


def expected_rate_uniform_envelope(core_xy_m, layout_xy_m, response_per_shower,
                                   envelope_area_m2: float, primary_flux_per_m2: float = 1.0,
                                   radius_m: float = 2000.0, width_m: float = 30.0):
    """Area-normalized integral of a per-core response, with smooth support.

    If core_xy are uniformly sampled in a FIXED envelope of area A_B,
    output = primary_flux * A_B * mean[ coverage(core_i) * response_i ].
    The response is a differentiable per-shower probability/score provided by
    the caller. It should NOT be the unscaled secondary particle density.
    """
    if envelope_area_m2 <= 0:
        raise ValueError("envelope_area_m2 must be positive")
    coverage = soft_union_coverage(core_xy_m, layout_xy_m, radius_m, width_m)
    response = torch.as_tensor(response_per_shower, dtype=coverage.dtype, device=coverage.device)
    if response.shape != coverage.shape:
        raise ValueError("response must have one scalar per core")
    return primary_flux_per_m2 * envelope_area_m2 * (coverage * response).mean()
