# SWGO surrogate showers at fixed working points (layout-free, CSV)

Showers from the SWGOLO surrogate at the working points of the lateral-density
fits in Recabarren Vergara et al., "Ground-Level Signatures of Gamma- and
Proton-Induced Extensive Air Showers in the PeV Range" (submitted to
*Universe*, 2026). No detector layout is involved.

Made on 3 December 2026.

## Working points

Eight cases: gamma and proton primaries, at 0.7 and 7 PeV, at zenith angles of
15 and 35 degrees. The manuscript also has 0.07 PeV. It is left out because
the surrogate is defined only from 0.1 to 10 PeV.

100 showers per case in this first release (shower ids 0 to 99).

## What a shower is here

The surrogate gives one average lateral density curve per case. A shower is a
random realization of that curve: the number of electromagnetic particles
(electrons, positrons and photons together) and the number of muons in 30
concentric rings around the shower axis, each 100 m wide, from 0 to 3000 m.
The counts are independent Poisson draws around the expected count of each
ring. This is the ring binning used for the lateral profiles in the
manuscript.

All showers of one case share the same average curve. They differ only by
counting noise. The surrogate has no shower-to-shower fluctuations.

## Model

`SWGOShowerSurrogate.densities()` from `swgo_benchmark_v2/swgo_surrogate.py`,
<https://github.com/tdorigo/SWGOLO>, branch `feature/benchmark_v2`, commit
`0c7dca7`, in its default `table` mode. It follows `swgolo199SA.cpp`:

    rho_em(r) = p0_e * exp(-p1_e * r^p2_e)
    rho_mu(r) = 0.02 * p0_mu * exp(-r^p2_mu)

`r` is the distance from the shower axis in metres, floored at 2 m. Densities
are in particles per square metre of the plane transverse to the shower axis.
The density per square metre of ground is `rho * cos(theta)`. Ring counts are
the same in both conventions. No accidental background is added, because that
is defined per detector.

## Files

| file | content |
|---|---|
| `cases.csv` | one row per working point, with its p0, p1, p2 |
| `curves.csv` | the average density curves |
| `rings.csv` | ring edges, areas and expected counts |
| `showers_0000000_0000099.csv` | counts per ring for showers 0 to 99 of every case |
| `manifest.txt`, `sha256.txt` | provenance and checksums |

### `cases.csv`

| column | unit | meaning |
|---|---|---|
| `case` | | name of the working point, e.g. `gamma_E0.7PeV_th15deg` |
| `primary`, `primary_label` | | `gamma` (0) or `proton` (1) |
| `energy_pev` | PeV | primary energy |
| `theta_deg`, `theta_rad` | degree, rad | zenith angle |
| `p0_e`, `p1_e`, `p2_e` | | parameters of the electromagnetic curve |
| `p0_mu`, `p1_mu`, `p2_mu` | | parameters of the muon curve (`p1_mu` is 1) |

### `curves.csv`

| column | unit | meaning |
|---|---|---|
| `case` | | working point |
| `r_m` | m | distance from the shower axis, 2 to 3000 m |
| `rho_em_m2` | 1/m^2 | electromagnetic density |
| `rho_mu_m2` | 1/m^2 | muon density |

### `rings.csv`

| column | unit | meaning |
|---|---|---|
| `case`, `ring` | | working point and ring index, 0 to 29 |
| `r_in_m`, `r_out_m` | m | inner and outer radius of the ring |
| `area_m2` | m^2 | ring area in the transverse plane |
| `mean_n_em`, `mean_n_mu` | | expected number of particles in the ring |

### `showers_*.csv`

| column | meaning |
|---|---|
| `case` | working point |
| `shower_id` | index of the shower within its case |
| `ring` | ring index |
| `n_em` | number of electromagnetic particles in the ring |
| `n_mu` | number of muons in the ring |

## Adding more showers later

Every shower has its own random stream, derived from the seed (2026), the
working point and the shower id. A shower does not depend on how many showers
are made, on the order, or on the split into runs. To add showers 100 to 999:

    python make_working_points.py OUTDIR --repo <SWGOLO checkout> --start 100 --count 900 --seed 2026

This writes `showers_0000100_0000999.csv`; the existing file stays valid. This
was tested: 100 showers plus 20 made later are identical to 120 made at once.

Two conditions keep this true. The ring definition must stay the same, and the
runs should use the same NumPy version (1.25.1 here), because NumPy does not
promise identical random streams across versions.

## Checks made on this release

- The curves equal the formula evaluated with the tabulated p0, p1, p2.
- The expected ring counts agree with an independent numerical sum to 8e-10.
- A block of showers generated on its own is identical to the same showers
  inside the full run.
- The mean of the 100 showers agrees with the expected count in every ring;
  the largest deviation is 3.0 standard errors over 480 comparisons.

## Not in these files

The comparison with the manuscript's fits (its Table A1) is separate work. Two
points matter for it: the manuscript lists electrons and photons separately
and with lower particle-energy thresholds, and its densities are per ground
area.
