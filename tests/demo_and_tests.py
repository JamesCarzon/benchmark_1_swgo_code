# Vendored from SWGOLO (github.com/tdorigo/SWGOLO), branch feature/benchmark_v2,
# commit 0c7dca7, swgo_benchmark_v2/; author Federico Nardi; CC0 1.0.
"""Smoke tests: tabulation, geometry, Poisson reproducibility, autodiff."""
import math
from pathlib import Path
import torch
from swgo_surrogate import SWGOShowerSurrogate, THETA_MAX
from config import PHOTON_FIT as PHOTON_PAR_FILE, PROTON_FIT as PROTON_PAR_FILE  # swgo_dsbo: from config.ini

p = Path(__file__).resolve().parent
m = SWGOShowerSurrogate(p / PHOTON_PAR_FILE, p / PROTON_PAR_FILE, mode="table")
a = SWGOShowerSurrogate(p / PHOTON_PAR_FILE, p / PROTON_PAR_FILE, mode="analytic")
for kind in ("eg", "ep", "mg", "mp"):
    for e in (0.1, 1.0, 3.7, 10.0):
        for t in (0.0, THETA_MAX / 2, THETA_MAX):
            pt = m.parameters(kind, e, t)
            assert pt.isfinite().all(), (kind, e, t, pt)
            if abs(e * 10 - round(e * 10)) < 1e-10:  # coincide at tabulation E knots only
                if t in (0.0, THETA_MAX):
                    torch.testing.assert_close(pt, a.parameters(kind, e, t), atol=1e-8, rtol=1e-9)

xy = torch.tensor([[40.0, 20.0], [90.0, -30.0], [-50.0, 150.0]], dtype=torch.float64, requires_grad=True)
energy = torch.tensor([0.85], dtype=torch.float64, requires_grad=True)
theta = torch.tensor([0.25], dtype=torch.float64, requires_grad=True)
phi = torch.tensor([0.6], dtype=torch.float64, requires_grad=True)
core = torch.tensor([[10.0, -15.0]], dtype=torch.float64, requires_grad=True)
rates = m.rates(xy, energy, theta, phi, core, "gamma")
objective = rates["muon"].sum() + rates["electromagnetic"].sum()
g_xy, g_energy, g_theta, g_phi, g_core = torch.autograd.grad(objective, (xy, energy, theta, phi, core))
assert all(g.isfinite().all() for g in (g_xy, g_energy, g_theta, g_phi, g_core))

h = 1e-3
with torch.no_grad():
    plus = xy.clone(); minus = xy.clone()
    plus[0,0] += h; minus[0,0] -= h
    def val(pos):
        r = m.rates(pos, energy.detach(), theta.detach(), phi.detach(), core.detach(), "gamma")
        return (r["muon"]+r["electromagnetic"]).sum().item()
    fd = (val(plus)-val(minus))/(2*h)
assert math.isclose(fd, g_xy[0,0].item(), rel_tol=1e-5, abs_tol=1e-6), (fd,g_xy[0,0])

sample = m.sample_counts(rates, generator=torch.Generator().manual_seed(2))
assert sample["muon"].shape == (1, 3)
assert sample["electromagnetic"].shape == (1, 3)
assert (sample["muon"] >= 0).all()
# Cross-language check: 80 evaluations from independent ROOT-free C++ translation
# of the formulas in the supplied swgolo199SA.cpp.
reference = p / "reference_fluxes.txt"
if reference.exists():
    for line in reference.read_text().splitlines():
        kind, e, t, radius, ref = map(float, line.split())
        is_muon = int(kind) % 2 == 1
        primary = "gamma" if int(kind) < 2 else "proton"
        de, dm = m.densities(primary, e, t, radius)
        value = (dm if is_muon else de).item() * (math.pi * 1.91**2)
        value = min(max(value, 1e-26), 1e13)
        assert math.isclose(value, ref, rel_tol=2e-11, abs_tol=1e-25), (kind,e,t,radius,value,ref)
# At the worst fitted corner, negative unphysical EM amplitudes are floored.
assert (m.eg_table[:, :, 0] < 0).any()  # Original coefficient/cubic phenomenon
edge = m.rates([[10.0,0.0]],0.1,math.radians(49),0.0,[0.0,0.0],"gamma")
assert (edge["electromagnetic"] >= 0).all()
print("PASS: parameters, source-formula reference, gradients, clipping, and Poisson sampling")
print("Example expected counts (EM):", rates["electromagnetic"].detach().numpy().round(5))
print("Example expected counts (mu):", rates["muon"].detach().numpy().round(5))
print("Autograd d(sum counts)/d(x0 of first detector):",g_xy[0,0].item()," finite difference:",fd)

# Timing validation: direct EffectiveTime C++ sign/unit convention.
c_light = 0.29979
flat = m.rates([[0.0, 0.0], [100.0, 0.0], [0.0, 50.0]],
               1.0, math.pi / 6.0, 0.0, [0.0, 0.0], "gamma")
expected_ns = torch.tensor([[0.0, 50.0/c_light, 0.0]], dtype=torch.float64)
torch.testing.assert_close(flat["t_expected_ns"], expected_ns, atol=1e-12, rtol=1e-12)

# Autograd for expected time w.r.t detector coordinates and shower angles.
xy_time = torch.tensor([[20.0, -5.0], [-40.0, 15.0]], dtype=torch.float64, requires_grad=True)
theta_time = torch.tensor(0.4, dtype=torch.float64, requires_grad=True)
phi_time = torch.tensor(0.6, dtype=torch.float64, requires_grad=True)
time_rates = m.rates(xy_time, 1.2, theta_time, phi_time, [3.0, 7.0], "proton")
tfunc = time_rates["t_expected_ns"].sum()
gxy, gth, gph = torch.autograd.grad(tfunc, (xy_time, theta_time, phi_time))
assert gxy.isfinite().all() and gth.isfinite() and gph.isfinite()
assert math.isclose(gxy[0, 0].item(), math.sin(0.4) * math.cos(0.6) / c_light, rel_tol=1e-12)

# Conditional Gaussian signal only: empirical time scatter decreases as 1/sqrt(N).
# Construct controlled rates to exercise no hits, signal-only, background-only,
# and mixed signal/background, independently of the fitted atmosphere model.
t = torch.tensor([[30., -20., 75., 10.]], dtype=torch.float64)
rates_test = {"t_expected_ns": t,
    "electromagnetic_signal": torch.tensor([[0., 100., 0., 20.]], dtype=torch.float64),
    "electromagnetic": torch.tensor([[0., 100., 20., 40.]], dtype=torch.float64),
    "muon_signal": torch.tensor([[0., 4., 0., 0.]], dtype=torch.float64),
    "muon": torch.tensor([[0., 4., 0., 20.]], dtype=torch.float64)}
timing = m.sample_observations(rates_test, sigma_time_ns=10., generator=torch.Generator().manual_seed(2026))
for species in ("electromagnetic", "muon"):
    assert (timing[species] == timing[species + "_signal"] + timing[species + "_background"]).all()
    assert (timing[species] >= 0).all()
assert torch.isnan(timing["t_e_ns"][0, 0])
assert torch.isnan(timing["t_mu_ns"][0, 0])
assert torch.isfinite(timing["t_e_ns"][0, 1:]).all()
# The final muon cell can be empty by Poisson chance; only finite where n_mu>0.
assert torch.equal(torch.isnan(timing["t_mu_ns"]), timing["muon"] == 0)
assert torch.equal(torch.isnan(timing["t_e_ns"]), timing["electromagnetic"] == 0)

# Fixed random seeds -> repeat identical stochastic timing and count realizations
again = m.sample_observations(rates_test, sigma_time_ns=10., generator=torch.Generator().manual_seed(2026))
for k in timing:
    torch.testing.assert_close(timing[k], again[k], equal_nan=True)

# Statistically validate the signal-only time-mean width at high multiplicity.
stat_rates = {"t_expected_ns": torch.zeros((4000, 1), dtype=torch.float64),
              "electromagnetic_signal": torch.full((4000, 1), 100., dtype=torch.float64),
              "electromagnetic": torch.full((4000, 1), 100., dtype=torch.float64),
              "muon_signal": torch.zeros((4000, 1), dtype=torch.float64),
              "muon": torch.zeros((4000, 1), dtype=torch.float64)}
stat = m.sample_observations(stat_rates, generator=torch.Generator().manual_seed(17))
std = stat["t_e_ns"].std().item()
assert 0.8 < std < 1.2, std  # 10 ns / sqrt(100) ~= 1 ns
assert torch.isnan(stat["t_mu_ns"]).all()
print("PASS: timing geometry/autograd, signal+background, masks, reproducibility and sigma/sqrt(N)")
