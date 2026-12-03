# SWGO shower surrogate — model and validation notes

Detailed notes behind the top-level `README.md`. Section titles mentioning
v1/v2 refer to the development history of the generator.

This is a **small, reproducible PyTorch translation** of the shower lateral
profile in `swgolo199SA.cpp`, NOT a port of the complete SWGOLO optimization.
It uses the SWGOLO fit tables `Fit_Photon_10_pars.txt` and
`Fit_Proton_2_pars.txt`. The model estimates ground-level electromagnetic
(e± + gamma, not individually distinguished) and muon (mu±) particle densities
from gamma or proton primaries, then generates Poisson count data and simplified per-detector timing
observables for arbitrary sets of detector positions.

Sources: T. Dorigo et al., *Toward the end-to-end optimization of the SWGO array
layout*, Nucl. Phys. B (2025), sections 3.2 and 5.1; *On the Co-Design of
Scientific Experiments and Industrial Systems*, section 3.1; and specifically
`swgolo199SA.cpp` (SWGOLO commit `61272a7`). The C++ is authoritative when its present
implementation differs from the papers.

## Contents

- `swgo_surrogate.py`: small self-contained differentiable PyTorch class
- `generate_dataset.py`: command-line count and timing generator; exports `.npz` + JSON
- `demo_and_tests.py`: tests of tabulation, C++ reference, autograd, counts, timing and reproducibility
- `layout_example.csv`: deliberately simple 25-detector geometry, *not* an official SWGO layout
- `example_showers.npz` + `example_showers.json`: 200 illustrative showers, with expected counts and timing
- `../Fit_Photon_10_pars.txt`, `../Fit_Proton_2_pars.txt`: SWGOLO fit tables (SWGOLO root folder)
- `validate_cpp_reference.cpp` + `reference_fluxes.txt`: ROOT-free C++ comparison oracle and 80 numerical cases

## Command-line usage

See the top-level README for environment setup.

```bash
python generate_dataset.py --layout layout_example.csv --events 1000 --save-expected --out my_showers.npz
```

To use **your own geometry**, prepare a CSV with header `x_m,y_m`, one detector
center per row, in meters. Then:

```bash
python generate_dataset.py --layout my_layout.csv --events 1000 --radius-m 1.91 --out custom.npz
```

Change `--radius-m` for different equal-area detector units; for nonidentical
areas, use the class API directly with one area per detector.
Timing is **on by default**, with `--sigma-time-ns 10` and
`--integration-window-ns 128`. Use `--no-timing` for the old count-only format. Use `--mode analytic`
for the smooth underlying parametrization rather than the original 100×100
lookup; `--no-background` removes the uniform accidental rate; `--save-expected`
includes the true mean counts as well as Poisson realizations.

## Use the model in PyTorch

```python
import torch
from swgo_surrogate import SWGOShowerSurrogate

model = SWGOShowerSurrogate("../Fit_Photon_10_pars.txt", "../Fit_Proton_2_pars.txt",
                            mode="table")
xy = torch.tensor([[20., 0.], [60., 30.], [-40., 80.]],
                  dtype=torch.float64, requires_grad=True)
rates = model.rates(xy, energy_pev=0.85, theta_rad=0.25,
                    phi_rad=0.6, core_xy=[10., -15.], primary="gamma")
# Output tensors have shape (number_of_showers, number_of_detectors).
print(rates["electromagnetic"], rates["muon"])

# Gradients of expected counts w.r.t. detector geometry:
utility = rates["electromagnetic"].sum() + rates["muon"].sum()
grad_xy = torch.autograd.grad(utility, xy)[0]
print(grad_xy)

# Stochastic observations are NOT differentiable via torch.poisson:
with torch.no_grad():
    counts = model.sample_counts(rates, generator=torch.Generator().manual_seed(123))
print(counts)

# Differentiable planar-front expected crossing time, in ns:
t_exp = rates["t_expected_ns"]
grad_t = torch.autograd.grad(t_exp.sum(), xy)[0]

# Simulated category-wise mean crossing times, with NaN for empty tanks:
obs = model.sample_observations(rates, sigma_time_ns=10.,
                                generator=torch.Generator().manual_seed(123))
print(obs["t_e_ns"], obs["t_mu_ns"])
```

For a **mixed gamma/proton batch**, call `rates()` separately on each subset of
shower truth, as `generate_dataset.py` does. One invocation accepts a scalar
or batch vector of energies, zenith angles and azimuths; one core location
per shower; and any number of detector XY coordinates. Rate outputs are
per-detector *expectations*, not event-level particle trajectories.

## Mathematical translation and units

- Primary energy: **0.1–10 PeV**; zenith `theta`: **0–65 degrees**;
  azimuth `phi`: radians; all distances: **meters**.
- The original CORSIKA-based fits are for **4,800 m altitude** and a
  **10 MeV** minimum secondary-momentum threshold, not an arbitrary site.
- Let `xe = 0.5 + 20 * ln(E / 0.1 PeV) / ln(100)`.
  At four angular anchors, each fitted parameter has the energy dependence
  specified in the C++ `ReadShowers()` routine. Angular dependence is a cubic
  through the four points at internal coordinate `x = 1,2,3,4`, with
  `x = 0.5 + 4*theta/theta_max` (so the physical range x=0.5..4.5
  includes extrapolation at the edges).
- Gamma electromagnetic amplitude `p0` uses `a*exp(b*xe**c)`;
  all other amplitudes use `exp(a)+exp(b*xe**c)`.
  For EM fits `p1,p2` are quadratic in `xe` at each angular anchor;
  for muons `p1=1`, and `p2` is quadratic.
- EM density: `rho_e = p0 * exp(-p1*R**p2)`.
  Muon density: `rho_mu = 0.02*p0*exp(-R**p2)` (factor 0.02 reproduces
  the original muon histogram normalization).
- The transverse-axis distance at detector `(xd, yd)` for a shower with
  ground core `(x0,y0)` is
  `R² = (xd-x0)²+(yd-y0)² - [sin(theta)*((xd-x0)*cos(phi)+(yd-y0)*sin(phi))]²`.
  The original uses `max(R, 2 m)` and the Python implementation does likewise.
- Expected signal **counts** at a horizontal detector of area `A` are
  `lambda = rho * A * cos(theta)` (C++ calls the functions without the
  projection factor, then multiplies by `cos(theta)` in shower generation).
- Original accidental backgrounds per m² in a 128 ns counting window are
  `rho_bg_mu = 1.826e-6 * 128`, `rho_bg_em = 0.200e-6 * 128`.
  Unlike the shower component, their expected count is not projected by cos(theta).
  Defaults are based on the source file; they are not a detector calibration.

## Simplified timing model (new in v1)

The code follows the main assumptions of v199SA C++ `EffectiveTime()`,
`GetCounts()` and `TimeAverage_SigPlusBgr()` but is deliberately *not a
bitwise-compatible sampling port*.

- Expected planar shower-front crossing time (relative to the core crossing):
  `t_exp = sin(theta)*((x-x0)*cos(phi)+(y-y0)*sin(phi))/0.29979`, in ns.
  This is exactly the C++ `EffectiveTime(..., mode=0)` expression, and is
  available as a **differentiable** `rates()["t_expected_ns"]` tensor.
- The code separately Poisson samples shower-origin signal and accidental
  background counts in each detector and category; totals equal `n_e`, `n_mu`.
- For `n_sig>0`, the signal particle mean time is Gaussian centered on `t_exp`,
  with std `sigma_time_ns/sqrt(n_sig)` (default 10 ns for one particle).
- For `n_bgr` up to four, the accidental mean is the average of independent
  uniform draws over `[t_exp-window/2, t_exp+window/2]`. At five or more
  accidentals a Gaussian approximation is used with the appropriate
  `window/sqrt(12*n_bgr)` mean standard deviation (window default 128 ns).
- The observed category mean time `t_e_ns` or `t_mu_ns` is the **count-weighted
  mean** of its signal and accidental sample means. With no count observed for
  that category, measured time is `NaN` (not 0 ns).

**Source discrepancy disclosed:** the actual v199SA
`TimeAverage_SigPlusBgr()` appears to contain erroneous inverse-variance
combination expressions for mixed components, and also resamples a Gaussian
and uses a `sqrt(n_sig-1)` variance convention. Rather than transplant that
apparent bug, this benchmark follows the simple count-weighting described
in the original C++ comments, with a single stochastic timing sample. Thus
stochastic timing arrays will not exactly match SWGOLO, although the
expected `EffectiveTime()` geometry matches. This is appropriate for a
reproducible solver benchmark, not for precision shower studies.

PyTorch autodiff applies to **expected counts** and **expected time** (and
likelihoods based on them), not to `torch.poisson` or sampled time arrays.
There are no individual particle tracks, hits, or absolute event timestamps.

## Numerical parity / differences

- `mode="table"` **reproduces the C++ mode-0 value path**: 100×100 grid,
  energy grid 0.1,0.2,...,10 PeV, angle grid 0,...,65 deg, bilinear
  interpolation of each p0,p1,p2. At 80 test points the Python results
  agree to `5.4e-15` relative error with the included independently
  compiled, ROOT-free C++ reference that follows the source equations.
  This is **not yet an end-to-end comparison with the original ROOT program**.
- The native C++ separately interpolates *analytic derivative tables* for
  `mode=2` and `mode=3`. **PyTorch instead differentiates the actual mode-0
  evaluated function**. They need not be identical away from grid nodes.
  In table mode energy/zenith derivatives have discontinuities in slope at
  lookup boundaries. Analytic mode gives a smooth function inside the domain.
- The angular cubic has an intrinsic unphysical region in the supplied
  gamma-electromagnetic fit: `p0` is negative at **36 of 10,000 grid points**,
  concentrated at 0.1–0.3 PeV and about 43–56 degrees. The C++ clips its
  returned expected count to at least `1e-26`, and we follow that in `rates()`;
  `densities()` returns zero for negative raw densities. This creates a
  nondifferentiable clipping boundary and needs to be disclosed in a benchmark.
- The 2 m distance floor likewise has zero PyTorch derivative inside the
  floor, which differs from some hand-coded C++ derivative branches.

## Dataset schema

`generate_dataset.py` outputs a compressed NPZ containing:

| field | shape | meaning |
|---|---|---|
| `layout_xy_m` | (N,2) | detector centers in m |
| `primary_label` | (B,) | 0=gamma, 1=proton |
| `energy_pev` | (B,) | primary energy, PeV |
| `theta_rad`, `phi_rad` | (B,) each | shower incident angles, radians |
| `core_xy_m` | (B,2) | ground core coordinates, m |
| `n_e`, `n_mu` | (B,N) each | sampled counts including accidentals |
| `mean_e`, `mean_mu` | (B,N) each | optional expected total counts, `--save-expected` |
| `t_expected_ns` | (B,N) | differentiable planar-front expectation, saved numerically (ns) |
| `t_e_ns`, `t_mu_ns` | (B,N) each | measured mean arrival time for EM/muons (ns); NaN if no observed count |
| `n_e_signal`, `n_mu_signal` | (B,N) each | separate sampled shower-origin counts |
| `n_e_background`, `n_mu_background` | (B,N) each | separate sampled accidental counts |

The illustrative generator draws gamma/proton with equal probability, energy
log-uniform from 0.1–10 PeV, `cos(theta)` uniformly over [cos65°,1], `phi`
uniformly in [0,2π], and cores uniformly over a rectangle surrounding the
layout by `--core-padding-m` on each side (legacy `--core-sampling bbox`; the
default is now the union of disks, see the v2 section below). **These sampling distributions are
benchmark conventions**, not physical cosmic-ray flux priors; change them
explicitly for the intended study. Seeds and batch size are recorded in JSON.

## Deliberate omissions / next iterations

- No independent event-by-event **shower-to-shower fluctuations**, CORSIKA
  particle-level tracks, or correlated detector counts; counts are independent
  Poisson draws conditional on one deterministic mean profile.
- No PMT response, tank efficiency, energy loss, threshold/trigger logic,
  count miscalibration, per-particle arrival times, or full reconstruction.
- No optimization objective or custom solver. This module returns differentiable
  *expectations* suitable for building a detector optimization benchmark, not
  pathwise differentiable sampled counts.
- No official benchmark A1–F1 layout CSVs are bundled (only toy XY grid).
- For large arrays, generate in batches to limit memory. Identical seeds and
  batch size reproduce the output; changing batching may change the stochastic
  Poisson draws.

## Recheck with the independent C++ reference

```bash
g++ -O2 -std=c++17 validate_cpp_reference.cpp -o /tmp/swgo_reference
/tmp/swgo_reference ../Fit_Photon_10_pars.txt ../Fit_Proton_2_pars.txt > reference_fluxes.txt
python demo_and_tests.py
```

The C++ test is intentionally ROOT-free. The full `swgolo199SA.cpp` requires
ROOT and its surrounding SWGOLO working directory; a later benchmark-release
validation should compare the module against the actual compiled full C++ code.

## v2: layout-dependent generation area and correct area weights

The default `generate_dataset.py` core sampler in **v2** is the union of radius
`--rslack-m` disks surrounding all detectors (2000 m by default, configurable
to 1500 m). This extends the physics generator with a separate **ground-core
proposal**; it does **not** alter the per-tank secondary particle flux or time.

The routine in `core_region.py` chooses one of N detectors uniformly, then draws
uniformly inside a radius-R disk around it. If the resulting core falls within
`k` detector disks, the probability density of sampling that point is
`q(x) = k / (N * pi * R^2)`. This yields exact importance weights
`core_weight_m2 = N * pi * R^2 / k` for area integration, without rejection.

Example:

```bash
python generate_dataset.py --layout layout_example.csv --events 5000 \
  --rslack-m 2000 --out union_showers.npz --save-expected
```

Added NPZ fields:

- `core_weight_m2` `(events,)`: weight `1/q(x)` in square metres.
- `core_multiplicity` `(events,)`: number of radius-R disks containing the core.
- `area_estimate_m2` scalar: Monte Carlo mean of `core_weight_m2`.

For any per-core response `f_i` (e.g. 0/1 trigger acceptance, or a probability
of detection), the **area integral** is estimated as:

```python
import numpy as np
d = np.load('union_showers.npz')
area_integral = np.mean(d['core_weight_m2'] * response_per_shower)
```

For a primary flux `J` expressed per m² of *horizontal ground area* and per
the associated energy/direction/time interval, `J * area_integral` gives the
expected detected event rate for that interval. Realistic fluxes also require
energy/direction spectral weighting and appropriate angle/projection factors.
The weights must **not** multiply per-detector Poisson means or particle counts.

**For differentiable layout optimization:** sampling new cores from moving
unit disks gives layout-dependent and discontinuous sample support. Instead,
pre-generate a COMMON fixed pool of cores uniformly in a fixed envelope large
enough to contain all allowed layouts + Rslack, and use the differentiable
`soft_union_coverage(cores, layout, radius_m=2000., width_m=30.)` from
`core_region.py`. Then estimate a layout-dependent area integral by
`A_envelope * mean(soft_coverage * response)`; see
`expected_rate_uniform_envelope` for the PyTorch implementation. This is a
**smooth approximation** to the union of disks, with a user-settable edge
width (30 m default). Reuse the same fixed cores across candidate layouts
(common random numbers). Gradients pass through coverage and any smooth
response, but not through observed Poisson counts or a hard trigger cut.

**Important caveat about current C++:** the v199SA C++ version draws a single
unrestricted point from the envelope, computes a soft acceptance `p_any(x)`
and stores `Ntrials_eff=1/p_any(x)` without actually accepting/rejecting that
point. This is not generally equal to the area-normalization correction
needed by an accepted-event sample. The Python v2 samples the hard disk union
with exact importance weights for dataset generation; smooth coverage with
fixed-envelope quadrature is a separate optimization-oriented convention.

The generator still includes `--core-sampling bbox --core-padding-m 300` for
backward compatibility with v1. In `bbox` mode all event weights equal the
rectangular area; it does not apply the union-of-disks cutoff.

The model remains a *benchmark approximation*: the radius 2000 m is the source
C++ default rather than a physically validated shower boundary. Compare
1500 m vs 2000 m as a sensitivity test when defining published benchmarks.
