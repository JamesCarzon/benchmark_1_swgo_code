#!/usr/bin/env python3
"""Layout-free SWGO surrogate showers at fixed working points, as CSV.

A working point (case) is a primary (gamma or proton), a primary energy and a
zenith angle. No detector layout is involved: a shower is described by the
number of electromagnetic particles and of muons in concentric rings around
the shower axis.

Model: SWGOShowerSurrogate.densities() from swgo_benchmark_v2/swgo_surrogate.py
(github.com/tdorigo/SWGOLO, branch feature/benchmark_v2), which follows
swgolo199SA.cpp:

    rho_em(r) = p0_e  * exp(-p1_e * r**p2_e)        particles / m^2
    rho_mu(r) = 0.02 * p0_mu * exp(-r**p2_mu)        particles / m^2

r is the distance from the shower axis in metres (floored at 2 m) and the
density is per unit area of the plane transverse to the shower axis. The
density per unit ground area is rho * cos(theta). Ring counts are the same in
both conventions.

Outputs in OUTDIR:
  cases.csv                    one row per working point, with p0, p1, p2
  curves.csv                   average density curves of each working point
  rings.csv                    ring edges, areas and expected counts per working point
  showers_<first>_<last>.csv   random counts per ring for showers <first>..<last>

Random numbers. Every shower has its own random stream, derived from
(seed, primary, energy, zenith, shower_id). A shower therefore does not depend
on how many showers are generated, on the order, or on the split into runs:
`--start 0 --count 100` followed later by `--start 100 --count 900` gives
exactly the showers of a single `--start 0 --count 1000` run. The ring
definition and the order of the draws (all electromagnetic rings, then all
muon rings) are part of the dataset definition and must not change between
runs.
"""
import argparse
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

PRIMARY_LABEL = {"gamma": 0, "proton": 1}
GL_X, GL_W = np.polynomial.legendre.leggauss(16)


def case_name(primary, energy_pev, theta_deg):
    return f"{primary}_E{energy_pev:g}PeV_th{theta_deg:g}deg"


def case_key(primary, energy_pev, theta_deg):
    """Stable integers that identify a working point in the random-stream key."""
    return (PRIMARY_LABEL[primary], int(round(energy_pev * 1000)), int(round(theta_deg * 100)))


def shower_rng(seed, key, shower_id):
    ss = np.random.SeedSequence(entropy=seed, spawn_key=(*key, int(shower_id)))
    return np.random.Generator(np.random.PCG64(ss))


def ring_integrals(density, edges, r_floor):
    """Integral of 2*pi*r*rho(r) over each ring, for both species."""
    out_e, out_m = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        pieces, lo = [], a
        if lo < r_floor:                       # flat density inside the radial floor
            hi = min(b, r_floor)
            pieces.append((lo, hi))
            lo = hi
        if lo < b:
            sub = np.geomspace(lo, b, 33)
            pieces += list(zip(sub[:-1], sub[1:]))
        se = sm = 0.0
        for x0, x1 in pieces:
            r = 0.5 * (x1 - x0) * GL_X + 0.5 * (x1 + x0)
            w = 0.5 * (x1 - x0) * GL_W * 2.0 * np.pi * r
            de, dm = density(r)
            se += float(np.sum(w * de))
            sm += float(np.sum(w * dm))
        out_e.append(se)
        out_m.append(sm)
    return np.array(out_e), np.array(out_m)


def draw_block(seed, key, start, count, mean_e, mean_m):
    n_e = np.empty((count, len(mean_e)), dtype=np.int64)
    n_m = np.empty((count, len(mean_m)), dtype=np.int64)
    for j in range(count):
        rng = shower_rng(seed, key, start + j)
        n_e[j] = rng.poisson(mean_e)           # order of draws is part of the definition
        n_m[j] = rng.poisson(mean_m)
    return n_e, n_m


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("outdir", type=Path)
    ap.add_argument("--repo", type=Path, required=True, help="SWGOLO checkout at branch feature/benchmark_v2")
    ap.add_argument("--energies-pev", type=float, nargs="+", default=[0.7, 7.0])
    ap.add_argument("--thetas-deg", type=float, nargs="+", default=[15.0, 35.0])
    ap.add_argument("--primaries", nargs="+", default=["gamma", "proton"], choices=list(PRIMARY_LABEL))
    ap.add_argument("--start", type=int, default=0, help="first shower_id of this run")
    ap.add_argument("--count", type=int, default=100, help="number of showers per working point in this run")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--ring-width-m", type=float, default=100.0)
    ap.add_argument("--r-max-m", type=float, default=3000.0)
    ap.add_argument("--mode", choices=["table", "analytic"], default="table")
    ap.add_argument("--check", action="store_true", help="run the built-in consistency checks")
    ap.add_argument("--showers-only", action="store_true",
                    help="write only the showers file (cases.csv, curves.csv and rings.csv come from another run)")
    ap.add_argument("--stats-out", type=Path, default=None,
                    help="also write partial per-ring statistics of this run, to be merged by ring_stats_merge.py")
    args = ap.parse_args()

    sys.path.insert(0, str(args.repo / "swgo_benchmark_v2"))
    from swgo_surrogate import SWGOShowerSurrogate, R_MIN  # noqa: E402

    model = SWGOShowerSurrogate(args.repo / "Fit_Photon_10_pars.txt", args.repo / "Fit_Proton_2_pars.txt",
                                mode=args.mode)
    args.outdir.mkdir(parents=True, exist_ok=True)
    nring = int(round(args.r_max_m / args.ring_width_m))
    edges = np.arange(nring + 1, dtype=np.float64) * args.ring_width_m
    r_curve = np.unique(np.concatenate([np.geomspace(R_MIN, args.r_max_m, 120), 0.5 * (edges[:-1] + edges[1:]),
                                        [100.0, 300.0, 1000.0]]))

    cases, curves, rings, partial = [], [], [], []
    worst_z, worst_int = 0.0, 0.0
    first, last = args.start, args.start + args.count - 1
    f_sh = args.outdir / f"showers_{first:07d}_{last:07d}.csv"
    f_part = f_sh.with_name(f_sh.name + ".part")      # renamed when complete
    wrote_header = False
    for primary in args.primaries:
        for energy in args.energies_pev:
            for theta_deg in args.thetas_deg:
                name, key = case_name(primary, energy, theta_deg), case_key(primary, energy, theta_deg)
                theta = math.radians(theta_deg)
                s = "g" if primary == "gamma" else "p"
                pe = model.parameters("e" + s, energy, theta).numpy()
                pm = model.parameters("m" + s, energy, theta).numpy()

                def density(r, primary=primary, energy=energy, theta=theta):
                    de, dm = model.densities(primary, energy, theta, torch.as_tensor(np.asarray(r, dtype=np.float64)))
                    return de.numpy(), dm.numpy()

                cases.append(dict(case=name, primary=primary, primary_label=PRIMARY_LABEL[primary],
                                  energy_pev=energy, theta_deg=theta_deg, theta_rad=theta,
                                  p0_e=pe[0], p1_e=pe[1], p2_e=pe[2], p0_mu=pm[0], p1_mu=pm[1], p2_mu=pm[2]))
                de, dm = density(r_curve)
                curves.append(pd.DataFrame(dict(case=name, r_m=r_curve, rho_em_m2=de, rho_mu_m2=dm)))
                mean_e, mean_m = ring_integrals(density, edges, R_MIN)
                area = np.pi * (edges[1:] ** 2 - edges[:-1] ** 2)
                rings.append(pd.DataFrame(dict(case=name, ring=np.arange(nring), r_in_m=edges[:-1], r_out_m=edges[1:],
                                               area_m2=area, mean_n_em=mean_e, mean_n_mu=mean_m)))
                n_e, n_m = draw_block(args.seed, key, args.start, args.count, mean_e, mean_m)
                ids = np.arange(args.start, args.start + args.count, dtype=np.int64)
                block = pd.DataFrame(dict(
                    case=pd.Categorical.from_codes(np.zeros(args.count * nring, dtype=np.int8), [name]),
                    shower_id=np.repeat(ids, nring), ring=np.tile(np.arange(nring), args.count),
                    n_em=n_e.ravel(), n_mu=n_m.ravel()))
                block.to_csv(f_part, index=False, mode="a" if wrote_header else "w", header=not wrote_header)
                wrote_header = True
                del block
                if args.stats_out is not None:
                    # deviations from the expected count keep the sums exact enough for 1e6 showers
                    de_, dm_ = n_e - mean_e, n_m - mean_m
                    partial.append(pd.DataFrame(dict(
                        case=name, ring=np.arange(nring), n=args.count,
                        em_expected=mean_e, em_sumdev=de_.sum(axis=0), em_sumdev2=(de_ ** 2).sum(axis=0),
                        em_min=n_e.min(axis=0), em_max=n_e.max(axis=0),
                        mu_expected=mean_m, mu_sumdev=dm_.sum(axis=0), mu_sumdev2=(dm_ ** 2).sum(axis=0),
                        mu_min=n_m.min(axis=0), mu_max=n_m.max(axis=0))))
                if args.check:
                    # 1. curve equals the formula evaluated with the tabulated p0, p1, p2
                    rr = np.maximum(r_curve, R_MIN)
                    fe = np.clip(pe[0] * np.exp(-pe[1] * rr ** pe[2]), 0, None)
                    fm = np.clip(0.02 * pm[0] * np.exp(-rr ** pm[2]), 0, None)
                    assert np.allclose(fe, de, rtol=1e-12, atol=0) and np.allclose(fm, dm, rtol=1e-12, atol=0), name
                    # 2. ring integrals against an independent fine trapezoid sum
                    rf = np.concatenate([np.linspace(0.0, R_MIN, 2001)[:-1],
                                         np.geomspace(R_MIN, args.r_max_m, 4_000_001)])
                    ge, gm = density(rf)
                    for g, mean in ((ge, mean_e), (gm, mean_m)):
                        f = 2.0 * np.pi * rf * g
                        cum = np.concatenate([[0.0], np.cumsum(0.5 * (f[1:] + f[:-1]) * np.diff(rf))])
                        ref = np.diff(np.interp(edges, rf, cum))
                        worst_int = max(worst_int, float(np.max(np.abs(mean / ref - 1.0))))
                    # 3. a block generated on its own equals the same showers inside this run
                    k0 = args.start + args.count // 2
                    kc = min(10, args.count - args.count // 2)
                    b_e, b_m = draw_block(args.seed, key, k0, kc, mean_e, mean_m)
                    o = k0 - args.start
                    assert np.array_equal(b_e, n_e[o:o + kc]) and np.array_equal(b_m, n_m[o:o + kc]), name
                    # 4. sample means against expected counts
                    for n, mean in ((n_e, mean_e), (n_m, mean_m)):
                        ok = mean * args.count >= 10
                        z = (n[:, ok].mean(axis=0) - mean[ok]) / np.sqrt(mean[ok] / args.count)
                        worst_z = max(worst_z, float(np.max(np.abs(z))))

    if not args.showers_only:
        pd.DataFrame(cases).to_csv(args.outdir / "cases.csv", index=False)
        pd.concat(curves, ignore_index=True).to_csv(args.outdir / "curves.csv", index=False)
        pd.concat(rings, ignore_index=True).to_csv(args.outdir / "rings.csv", index=False)
    f_part.rename(f_sh)
    if args.stats_out is not None:
        pd.concat(partial, ignore_index=True).to_csv(args.stats_out, index=False)
    print(f"working points: {len(cases)}; rings: {nring} x {args.ring_width_m:g} m; "
          f"showers per working point in this run: {args.count} (ids {first}..{last}); wrote {f_sh.name}")
    if args.check:
        assert worst_int < 1e-6, worst_int
        assert worst_z < 5.0, worst_z
        print("check 1: curves equal the formula with the tabulated p0, p1, p2")
        print(f"check 2: ring integrals agree with an independent sum, largest relative difference {worst_int:.1e}")
        print("check 3: a block of showers generated on its own is identical to the same showers in this run")
        print(f"check 4: sample means agree with expected counts, largest deviation {worst_z:.2f} sigma")


if __name__ == "__main__":
    main()
