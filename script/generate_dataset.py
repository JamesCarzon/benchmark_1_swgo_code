# Vendored from SWGOLO (github.com/tdorigo/SWGOLO), branch feature/benchmark_v2,
# commit 0c7dca7, swgo_benchmark_v2/; author Federico Nardi; CC0 1.0.
"""Generate an illustrative, reproducible NPZ benchmark for an arbitrary SWGO layout."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from swgo_surrogate import SWGOShowerSurrogate, THETA_MAX
from core_region import sample_union_disks, sample_bbox

import config  # swgo_dsbo: fit tables from config.ini (absolute paths)

PHOTON_PAR_FILE = config.PHOTON_FIT
PROTON_PAR_FILE = config.PROTON_FIT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layout", required=True, type=Path, help="CSV: x_m,y_m header, one detector per row")
    parser.add_argument("--events", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--out", type=Path, default=Path("swgo_example.npz"))
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--mode", choices=["table", "analytic"], default="table")
    parser.add_argument("--radius-m", type=float, default=1.91, help="Tank radius, defaults to SWGO A1")
    parser.add_argument("--core-sampling", choices=["union", "bbox"], default="union",
                        help="union: layout-dependent union of Rslack disks; bbox: legacy rectangle")
    parser.add_argument("--rslack-m", type=float, default=2000.0,
                        help="Radius of each core-generation disk, m (default 2000)")
    parser.add_argument("--core-padding-m", type=float, default=300.0,
                        help="Padding for legacy bbox mode only")
    parser.add_argument("--background", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--save-expected", action="store_true", help="Add floating mean count arrays to NPZ")
    parser.add_argument("--timing", action=argparse.BooleanOptionalAction, default=True,
                        help="Generate mean particle arrival times by species (default: enabled)")
    parser.add_argument("--sigma-time-ns", type=float, default=10.0,
                        help="Gaussian timing width for one signal particle, ns (default 10)")
    parser.add_argument("--integration-window-ns", type=float, default=128.0,
                        help="Uniform accidental arrival window, ns (default 128)")
    args = parser.parse_args()
    if args.events <= 0 or args.batch_size <= 0 or args.radius_m <= 0 or args.rslack_m <= 0 or args.sigma_time_ns <= 0 or args.integration_window_ns <= 0:
        parser.error("events, batch-size, radius-m, sigma-time-ns and integration-window-ns must be positive")
    layout = np.loadtxt(args.layout, delimiter=",", skiprows=1, ndmin=2)
    if layout.ndim != 2 or layout.shape[1] != 2:
        parser.error("layout must have two columns: x_m,y_m")
    root = Path(__file__).resolve().parent
    model = SWGOShowerSurrogate(root / PHOTON_PAR_FILE, 
                                root / PROTON_PAR_FILE,
                                mode=args.mode, include_background=args.background,
                                integration_window_ns=args.integration_window_ns)
    # Use the GPU when one is visible; force CPU with CUDA_VISIBLE_DEVICES="".
    # CPU and CUDA draw different Poisson/Gaussian streams, so the same seed
    # gives statistically equivalent but not identical datasets on the two.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(device)})" if device.type == "cuda" else ""))
    rng = np.random.default_rng(args.seed)
    generator = torch.Generator(device=device).manual_seed(args.seed + 1)
    n = args.events
    labels = rng.integers(0, 2, size=n, dtype=np.int8)  # 0=gamma, 1=proton
    energy = np.exp(rng.uniform(math.log(0.1), math.log(10.0), size=n))
    theta = np.arccos(rng.uniform(math.cos(THETA_MAX), 1.0, size=n))
    phi = rng.uniform(0, 2 * math.pi, size=n)
    if args.core_sampling == "union":
        core, core_area_weight, multiplicity = sample_union_disks(layout, n, args.rslack_m, rng=rng)
    else:
        core, core_area_weight = sample_bbox(layout, n, args.core_padding_m, rng=rng)
        multiplicity = np.zeros(n, dtype=np.int32)
    area_estimate_m2 = float(core_area_weight.mean())
    ne = np.zeros((n, len(layout)), dtype=np.int32)
    nm = np.zeros_like(ne)
    mean_e = np.zeros_like(ne, dtype=np.float64) if args.save_expected else None
    mean_m = np.zeros_like(ne, dtype=np.float64) if args.save_expected else None
    if args.timing:
        t_exp = np.zeros((n, len(layout)), dtype=np.float64)
        t_e = np.full((n, len(layout)), np.nan, dtype=np.float64)
        t_mu = np.full_like(t_e, np.nan)
        n_e_signal = np.zeros_like(ne)
        n_e_background = np.zeros_like(ne)
        n_mu_signal = np.zeros_like(ne)
        n_mu_background = np.zeros_like(ne)
    for start in range(0, n, args.batch_size):
        end = min(start + args.batch_size, n)
        for label, primary in ((0, "gamma"), (1, "proton")):
            indices = np.flatnonzero(labels[start:end] == label) + start
            if not len(indices):
                continue
            rates = model.rates(layout, energy[indices], theta[indices], phi[indices], core[indices],
                                primary=primary, area_m2=math.pi * args.radius_m**2)
            if args.timing:
                samples = model.sample_observations(rates, sigma_time_ns=args.sigma_time_ns, generator=generator)
                t_exp[indices] = rates["t_expected_ns"].detach().cpu().numpy()
                t_e[indices] = samples["t_e_ns"].cpu().numpy()
                t_mu[indices] = samples["t_mu_ns"].cpu().numpy()
                n_e_signal[indices] = samples["electromagnetic_signal"].cpu().numpy().astype(np.int32)
                n_e_background[indices] = samples["electromagnetic_background"].cpu().numpy().astype(np.int32)
                n_mu_signal[indices] = samples["muon_signal"].cpu().numpy().astype(np.int32)
                n_mu_background[indices] = samples["muon_background"].cpu().numpy().astype(np.int32)
            else:
                samples = model.sample_counts(rates, generator=generator)
            ne[indices] = samples["electromagnetic"].cpu().numpy().astype(np.int32)
            nm[indices] = samples["muon"].cpu().numpy().astype(np.int32)
            if args.save_expected:
                mean_e[indices] = rates["electromagnetic"].cpu().numpy()
                mean_m[indices] = rates["muon"].cpu().numpy()

    arrays = dict(layout_xy_m=layout, primary_label=labels, energy_pev=energy,
                  theta_rad=theta, phi_rad=phi, core_xy_m=core, n_e=ne, n_mu=nm,
                  core_weight_m2=core_area_weight, core_multiplicity=multiplicity,
                  area_estimate_m2=np.array(area_estimate_m2))
    if args.timing:
        arrays.update(t_expected_ns=t_exp, t_e_ns=t_e, t_mu_ns=t_mu,
                      n_e_signal=n_e_signal, n_e_background=n_e_background,
                      n_mu_signal=n_mu_signal, n_mu_background=n_mu_background)
    if args.save_expected:
        arrays["mean_e"] = mean_e
        arrays["mean_mu"] = mean_m
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **arrays)
    metadata = dict(description="SWGOLO v199SA lateral-surrogate benchmark (not CORSIKA)",
                    source="swgolo199SA.cpp + Fit_Photon_10_pars.txt + Fit_Proton_2_pars.txt",
                    units=dict(energy="PeV", position="m", angle="rad", area="m^2"),
                    sampling=dict(primary="uniform gamma/proton", energy="log-uniform 0.1..10 PeV",
                                  theta="uniform cos(theta), 0..65 degrees", phi="uniform 0..2pi",
                                  core=(f"uniform detector-disk mixture, Rslack={args.rslack_m}m, overlap-weighted"
                                        if args.core_sampling == "union" else
                                        f"uniform in layout bounding box expanded by {args.core_padding_m} m")),
                    core_sampling=args.core_sampling, rslack_m=args.rslack_m,
                    area_estimate_m2=area_estimate_m2,
                    normalization="For an observable f per core, area integral = mean(core_weight_m2 * f); do not multiply tank counts by weights",
                    label_mapping={"0": "gamma", "1": "proton"},
                    detector_radius_m=args.radius_m, seed=args.seed, interpolation=args.mode,
                    background=args.background, events=n, detectors=len(layout), batch_size=args.batch_size,
                    device=device.type,  # RNG stream (hence exact realisation) depends on cpu vs cuda
                    timing=dict(enabled=args.timing, model="count-weighted Gaussian signal + uniform background mean",
                                sigma_time_ns=args.sigma_time_ns, integration_window_ns=args.integration_window_ns,
                                reference="SWGOLO EffectiveTime(), GetCounts(), TimeAverage_SigPlusBgr()",
                                caveat="Intentional corrected count weighting and single sampling, not a bitwise C++ port",
                                missing_measurement="NaN for zero observed particles"))
    args.out.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Wrote {args.out} ({n} showers x {len(layout)} detectors) and metadata JSON")
    print(f"Core sampling: {args.core_sampling}, area estimate: {area_estimate_m2/1e6:.5g} km^2")


if __name__ == "__main__":
    main()
