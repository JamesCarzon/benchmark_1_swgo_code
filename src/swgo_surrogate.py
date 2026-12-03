# Vendored from SWGOLO (github.com/tdorigo/SWGOLO), branch feature/benchmark_v2,
# commit 0c7dca7, swgo_benchmark_v2/; author Federico Nardi; CC0 1.0.
"""SWGOLO v199SA shower surrogate: differentiable PyTorch translation.

Source: swgolo199SA.cpp, ReadShowers(), EFromG/P(), MFromG/P(),
EffectiveDistance(), EffectiveTime(), GetCounts() (the count/time-generation part).

Inputs: energies PeV, distances m, angles radians. The `mode='table'`
option reproduces the 100 x 100 energy/zenith bilinear lookup of C++ mode=0;
`mode='analytic'` evaluates the pre-tabulation formula directly. In both
cases gradients are obtained by PyTorch autograd.

This is a mean lateral-density model + Poisson count and simplified timing sampling; it is
NOT a CORSIKA event generator, not the SWGOLO detector response, and not
an implementation of the end-to-end optimization.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Union

import torch
from torch import nn

THETA_MAX = math.radians(65.0)
ENERGY_MIN = 0.1
ENERGY_MAX = 10.0
R_MIN = 2.0
C_M_PER_NS = 0.29979  # Original SWGOLO effective plane-front timing constant


def _load_coefficients(path: Union[str, Path]) -> tuple[torch.Tensor, torch.Tensor]:
    """Read 24 3-number rows: 12 EM rows then 12 muon rows.

    Original photon parameter file has 16 additional diagnostic/fit-summary
    records not read by ReadShowers() in v199SA; they are intentionally ignored.
    Returns (EM, muon) each of shape (4 angular anchors, 3 p rows, 3 q values).
    """
    path = Path(path)
    lines = [line.strip() for line in path.read_text().splitlines() if line.strip()]
    if len(lines) < 24:
        raise ValueError(f"{path}: expected at least 24 parameter rows, got {len(lines)}")
    data = []
    for i, line in enumerate(lines[:24], start=1):
        values = line.split()
        if len(values) != 3:
            raise ValueError(f"{path}: parameter row {i} must have 3 numbers")
        data.append([float(v) for v in values])
    p = torch.tensor(data, dtype=torch.float64).reshape(2, 4, 3, 3)
    return p[0], p[1]


class SWGOShowerSurrogate(nn.Module):
    """Expected ground secondary counts for arbitrary flat detector layouts.

    `mode='table'`: matches v199SA *values* (not its separately tabulated
                    analytic derivatives). Bilinear gradients have kinks at
                    lookup-grid boundaries.
    `mode='analytic'`: smooth underlying E/theta parameterization; it differs
                       slightly from the bilinear lookup between grid points.
    All tensors use float64, as in the original C++ implementation.
    """

    def __init__(
        self,
        photon_file: Union[str, Path],
        proton_file: Union[str, Path],
        mode: str = "table",
        r_min_m: float = R_MIN,
        integration_window_ns: float = 128.0,
        include_background: bool = True,
    ) -> None:
        super().__init__()
        if mode not in {"table", "analytic"}:
            raise ValueError("mode must be 'table' or 'analytic'")
        if r_min_m <= 0 or integration_window_ns < 0:
            raise ValueError("r_min_m must be positive; window must be nonnegative")
        self.mode = mode
        self.r_min_m = float(r_min_m)
        self.integration_window_ns = float(integration_window_ns)
        self.include_background = bool(include_background)

        eg, mg = _load_coefficients(photon_file)
        ep, mp = _load_coefficients(proton_file)
        self.register_buffer("eg_coeff", eg)
        self.register_buffer("mg_coeff", mg)
        self.register_buffer("ep_coeff", ep)
        self.register_buffer("mp_coeff", mp)

        # Original 100 x 100 lookup tables built by ReadShowers(); buffers are
        # constants, while interpolation fractions remain differentiable.
        energies = torch.arange(1, 101, dtype=torch.float64) / 10.0
        angles = torch.arange(100, dtype=torch.float64) * (THETA_MAX / 99.0)
        e_grid, t_grid = torch.meshgrid(energies, angles, indexing="ij")
        with torch.no_grad():
            for name in ("eg", "mg", "ep", "mp"):
                self.register_buffer(f"{name}_table", self._analytic_parameters(name, e_grid, t_grid))

    @property
    def device(self) -> torch.device:
        return self.eg_coeff.device

    @staticmethod
    def _lagrange_weights(theta: torch.Tensor) -> torch.Tensor:
        # C++ uses a cubic through four anchor values at x = 1,2,3,4.
        # Its evaluation coordinate is x = 0.5 + 4*theta/theta_max.
        x = 0.5 + 4.0 * theta / THETA_MAX
        return torch.stack((
            -(x - 2.0) * (x - 3.0) * (x - 4.0) / 6.0,
            (x - 1.0) * (x - 3.0) * (x - 4.0) / 2.0,
            -(x - 1.0) * (x - 2.0) * (x - 4.0) / 2.0,
            (x - 1.0) * (x - 2.0) * (x - 3.0) / 6.0,
        ), dim=-1)

    def _analytic_parameters(self, kind: str, energy: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
        """Return (..., 3) fitted (p0, p1, p2) before grid interpolation."""
        if kind not in ("eg", "mg", "ep", "mp"):
            raise ValueError("kind must be eg, mg, ep or mp")
        energy, theta = torch.broadcast_tensors(energy, theta)
        coeff = getattr(self, f"{kind}_coeff")  # (4, 3, 3)
        xe = 0.5 + 20.0 * (torch.log(energy) - math.log(0.1)) / math.log(100.0)
        xe = xe.unsqueeze(-1)  # (..., 1), broadcasts over 4 angle anchors
        weights = self._lagrange_weights(theta)

        c0 = coeff[:, 0, :]  # 4 x 3
        if kind == "eg":
            # C++: PXeg[j=0][0] * exp(PXeg[0][1] * xe^PXeg[0][2])
            p0_at_anchors = c0[:, 0] * torch.exp(c0[:, 1] * xe.pow(c0[:, 2]))
        else:
            # C++: exp(PX[0][0]) + exp(PX[0][1] * xe^PX[0][2])
            p0_at_anchors = torch.exp(c0[:, 0]) + torch.exp(c0[:, 1] * xe.pow(c0[:, 2]))
        p0 = (weights * p0_at_anchors).sum(dim=-1)

        c2 = coeff[:, 2, :]
        p2_at_anchors = c2[:, 0] + c2[:, 1] * xe + c2[:, 2] * xe.square()
        p2 = (weights * p2_at_anchors).sum(dim=-1)
        if kind in ("mg", "mp"):
            p1 = torch.ones_like(p0)  # muon form: exp(-R^p2)
        else:
            c1 = coeff[:, 1, :]
            p1_at_anchors = c1[:, 0] + c1[:, 1] * xe + c1[:, 2] * xe.square()
            p1 = (weights * p1_at_anchors).sum(dim=-1)
        return torch.stack((p0, p1, p2), dim=-1)

    def parameters(self, kind: str, energy_pev, theta_rad) -> torch.Tensor:
        """Get p0, p1, p2, differentiable w.r.t energy and zenith angle."""
        energy = torch.as_tensor(energy_pev, dtype=torch.float64, device=self.device)
        theta = torch.as_tensor(theta_rad, dtype=torch.float64, device=self.device)
        energy, theta = torch.broadcast_tensors(energy, theta)
        if bool(((energy < ENERGY_MIN - 1e-12) | (energy > ENERGY_MAX + 1e-12)).any()):
            raise ValueError("Primary energy must be in [0.1, 10] PeV")
        if bool(((theta < -1e-12) | (theta > THETA_MAX + 1e-12)).any()):
            raise ValueError("Zenith angle must be between 0 and 65 degrees")
        if self.mode == "analytic":
            return self._analytic_parameters(kind, energy, theta)

        # Match the bilinear interpolation of 100 bins in original C++ mode=0.
        # Clamp *indices* to 0..98, so 10 PeV and 65 deg use upper corners.
        xi = (energy - 0.1) / 0.1
        yi = theta * (99.0 / THETA_MAX)
        i0 = torch.floor(xi.detach()).long().clamp(0, 98)
        j0 = torch.floor(yi.detach()).long().clamp(0, 98)
        fe = (energy - (0.1 + i0.to(dtype=energy.dtype) * 0.1)) / 0.1
        ft = (theta - j0.to(dtype=theta.dtype) * (THETA_MAX / 99.0)) / (THETA_MAX / 99.0)
        tab = getattr(self, f"{kind}_table")
        a = tab[i0, j0]
        b = tab[i0 + 1, j0]
        c = tab[i0, j0 + 1]
        d = tab[i0 + 1, j0 + 1]
        low = a + ft.unsqueeze(-1) * (c - a)
        high = b + ft.unsqueeze(-1) * (d - b)
        return low + fe.unsqueeze(-1) * (high - low)

    def densities(self, primary: str, energy_pev, theta_rad, radius_m) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (electromagnetic, muon) shower densities in particles/m^2.

        E/momentum response, projected area, background, and Poisson sampling
        are *not* applied here. R >= 2 m reproduces C++'s radial floor.
        """
        if primary not in ("gamma", "proton"):
            raise ValueError("primary must be 'gamma' or 'proton'")
        r = torch.as_tensor(radius_m, dtype=torch.float64, device=self.device)
        r = torch.clamp_min(r, self.r_min_m)
        suffix = "g" if primary == "gamma" else "p"
        pe = self.parameters("e" + suffix, energy_pev, theta_rad)
        pm = self.parameters("m" + suffix, energy_pev, theta_rad)
        pe0, pe1, pe2 = pe.unbind(dim=-1)
        pm0, _, pm2 = pm.unbind(dim=-1)
        de = pe0 * torch.exp(-pe1 * r.pow(pe2))
        dm = 0.02 * pm0 * torch.exp(-r.pow(pm2))
        # Directly matches C++'s mode=0 positive floor/cap applied to per-tank
        # count; floor is applied below after area scaling to match exactly.
        # Negative p0 from the original angular cubic can occur for low-E,
        # large-theta gamma EM showers. C++ floors the per-tank rate to 1e-26.
        # At the density level, return nonnegative values.
        return torch.clamp_min(de, 0.0), torch.clamp_min(dm, 0.0)

    def rates(
        self,
        layout_xy,
        energy_pev,
        theta_rad,
        phi_rad,
        core_xy,
        primary: str,
        area_m2=math.pi * 1.91**2,
    ) -> dict[str, torch.Tensor]:
        """Expected counts for B showers and N detectors; shapes (B,N).

        layout_xy: (N,2) detector positions on horizontal ground, m.
        energy_pev/theta_rad/phi_rad: scalar or (B,) tensors.
        core_xy: (2,) common shower core or (B,2) cores on ground, m.
        primary: 'gamma' or 'proton' (homogeneous batch; split mixtures).
        area_m2: sensitive horizontal area per unit (scalar or N-vector).

        Returns 'electromagnetic' and 'muon' including accidental backgrounds,
        their '..._signal' components, and 'radius_m' (transverse axis distance).
        """
        xy = torch.as_tensor(layout_xy, dtype=torch.float64, device=self.device)
        if xy.ndim != 2 or xy.shape[1] != 2:
            raise ValueError("layout_xy must have shape (N,2)")
        core = torch.as_tensor(core_xy, dtype=torch.float64, device=self.device)
        if core.shape == (2,):
            core = core[None, :]
        if core.ndim != 2 or core.shape[1] != 2:
            raise ValueError("core_xy must have shape (2,) or (B,2)")
        energy = torch.atleast_1d(torch.as_tensor(energy_pev, dtype=torch.float64, device=self.device))
        theta = torch.atleast_1d(torch.as_tensor(theta_rad, dtype=torch.float64, device=self.device))
        phi = torch.atleast_1d(torch.as_tensor(phi_rad, dtype=torch.float64, device=self.device))
        energy, theta, phi, x0, y0 = torch.broadcast_tensors(energy, theta, phi, core[:, 0], core[:, 1])
        dx = xy[None, :, 0] - x0[:, None]
        dy = xy[None, :, 1] - y0[:, None]
        longitudinal = torch.sin(theta)[:, None] * (
            dx * torch.cos(phi)[:, None] + dy * torch.sin(phi)[:, None]
        )
        # EffectiveDistance() in C++: R^2 = dx^2 + dy^2 - longitudinal^2,
        # with R >= Rmin. Squared-distance floor avoids NaN derivatives at core.
        radius = torch.sqrt(torch.clamp_min(dx.square() + dy.square() - longitudinal.square(), self.r_min_m**2))

        de, dm = self.densities(primary, energy[:, None], theta[:, None], radius)
        area = torch.as_tensor(area_m2, dtype=torch.float64, device=self.device)
        if bool((area <= 0).any()):
            raise ValueError("area_m2 must be positive")
        # Area in plane transverse to shower is A*cos(theta): exactly as the
        # C++ GenerateShower() multiplies MFromG/P and EFromG/P by ct.
        em_signal = torch.clamp(de * area, min=1e-26, max=1e13) * torch.cos(theta)[:, None]
        mu_signal = torch.clamp(dm * area, min=1e-26, max=1e13) * torch.cos(theta)[:, None]
        # C++ Bgr_mu_per_m2 = 0.000001826 * IntegrationWindow (128ns)
        #     Bgr_e_per_m2  = 0.000000200 * IntegrationWindow.
        if self.include_background:
            em_background = area * (0.000000200 * self.integration_window_ns)
            mu_background = area * (0.000001826 * self.integration_window_ns)
        else:
            em_background = torch.zeros_like(em_signal)
            mu_background = torch.zeros_like(mu_signal)
        return {
            "electromagnetic": em_signal + em_background,
            "muon": mu_signal + mu_background,
            "electromagnetic_signal": em_signal,
            "muon_signal": mu_signal,
            "radius_m": radius,
            "t_expected_ns": longitudinal / C_M_PER_NS,
        }

    @torch.no_grad()
    def sample_counts(self, rates: dict[str, torch.Tensor], generator: torch.Generator | None = None):
        """Poisson counts per detector, independently given the mean profiles.

        This sampling operation is *not* pathwise differentiable. Differentiate
        the expectation via rates() or a differentiable likelihood instead.
        """
        return {
            "electromagnetic": torch.poisson(rates["electromagnetic"], generator=generator).to(torch.int64),
            "muon": torch.poisson(rates["muon"], generator=generator).to(torch.int64),
        }

    @torch.no_grad()
    def sample_observations(
        self,
        rates: dict[str, torch.Tensor],
        sigma_time_ns: float = 10.0,
        generator: torch.Generator | None = None,
    ) -> dict[str, torch.Tensor]:
        """Sample counts AND mean arrival times for each detector and species.

        The v199SA C++ code (GetCounts/TimeAverage_SigPlusBgr) uses Gaussian
        signal arrival times, uniform accidental times over a centered window,
        and records category-wise time averages (Te, Tm), not individual hits.
        We implement that *intended* simple model with a mathematically correct
        count-weighted average and a single sampling stage. The original C++
        has a nonstandard inverse-variance expression and resamples a Gaussian;
        this is NOT claimed to be bitwise or distributionally identical to it.

        Signal average | Nsig : Normal(t_expected, sigma/sqrt(Nsig)).
        Background average | Nb<=4 : mean of Nb uniform window draws.
        Background average | Nb>=5 : normal approximation to the sample mean
            with std = window/sqrt(12*Nb), for vectorized fast generation.
        Combined mean time = (Nsig*Tsig + Nb*Tbgr)/(Nsig+Nb).
        No measured time for Nsig+Nb=0: NaN (not a spurious 0ns).

        Signal/background Poisson components are sampled independently. Their
        totals match the probability law of sample_counts() but need not match
        its realization for a fixed RNG seed.

        Tensor shapes: (batch_size, number_of_detectors). All times in ns.
        Sampling is not differentiated. `rates['t_expected_ns']` *is* smooth
        in layout XY, core XY, theta and phi, and is autograd-compatible.
        """
        if sigma_time_ns <= 0 or not math.isfinite(sigma_time_ns):
            raise ValueError("sigma_time_ns must be a positive, finite number")
        if "t_expected_ns" not in rates:
            raise KeyError("rates() must provide t_expected_ns")
        t_expected = rates["t_expected_ns"]
        obs = {"t_expected_ns": t_expected}
        for species, letter in (("electromagnetic", "e"), ("muon", "mu")):
            mu_sig = rates[species + "_signal"]
            mu_bgr = rates[species] - mu_sig
            # Avoid tiny subtraction negatives from roundoff.
            n_sig = torch.poisson(mu_sig, generator=generator).to(torch.int64)
            n_bgr = torch.poisson(mu_bgr.clamp_min(0), generator=generator).to(torch.int64)
            n_total = n_sig + n_bgr
            shape = n_total.shape
            # Average Gaussian signal crossing time.
            # One observed signal particle retains width sigma_time_ns.
            z_sig = torch.randn(shape, dtype=t_expected.dtype, device=t_expected.device, generator=generator)
            t_sig_offset = sigma_time_ns * z_sig / torch.sqrt(n_sig.clamp_min(1).to(t_expected.dtype))

            # Up to four background particles: exact average of centered
            # independent uniforms, without constructing per-particle tracks.
            u_sum = torch.zeros_like(t_expected)
            for k in range(1, 5):
                u = torch.rand(shape, dtype=t_expected.dtype, device=t_expected.device, generator=generator)
                u_sum = u_sum + torch.where(n_bgr >= k, u - 0.5, 0.0)
            t_bgr_offset = self.integration_window_ns * u_sum / n_bgr.clamp_min(1)

            # For five or more background crossings use CLT approximation.
            large = n_bgr >= 5
            z_bgr = torch.randn(shape, dtype=t_expected.dtype, device=t_expected.device, generator=generator)
            bgr_approx = self.integration_window_ns * z_bgr / torch.sqrt(12.0 * n_bgr.clamp_min(1))
            t_bgr_offset = torch.where(large, bgr_approx, t_bgr_offset)

            delta = (n_sig * t_sig_offset + n_bgr * t_bgr_offset) / n_total.clamp_min(1)
            t_obs = torch.where(n_total > 0, t_expected + delta, torch.full_like(t_expected, float("nan")))
            obs[species] = n_total
            obs[species + "_signal"] = n_sig
            obs[species + "_background"] = n_bgr
            obs["t_" + letter + "_ns"] = t_obs
        return obs
