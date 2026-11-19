"""Compare reconstruction networks on the same showers over a set of layouts.

For every test layout, simulates the same showers (the networks' training distribution:
gamma and proton 1:1, energy uniform in 0.1-10 PeV, cores within +-1 km) and
reconstructs them with each network. One row per layout:

    layout map | pointing error vs energy | energy error vs energy

Only gamma showers the array sees (reconstructability > 0.5) enter the resolution panels.

Default test layouts: the training rings, Layout_1000, the final layouts of the baseline
optimization runs (if present), and --n_random random disk layouts drawn from a seed not
used for any training data.

Usage:
    python compare_networks.py --models swgolo_cl swgolo_cl_disk
"""

import argparse

parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
parser.add_argument("--models", nargs="+", required=True,
                    help="network names; each is loaded from <results>/swgolo/NAME/NAME.pth")
parser.add_argument("--layout", action="append", default=[], metavar="LABEL=PATH",
                    help="test layout file (two columns x y, metres); repeatable; replaces the default set")
parser.add_argument("--runs", nargs="*", default=["swgolo_cl_rings", "swgolo_cl_l1000"],
                    help="optimization runs whose final layouts are added to the default set")
parser.add_argument("--n_random", type=int, default=3, help="held-out random disk layouts in the default set")
parser.add_argument("--layout_seed", type=int, default=10**9,
                    help="seed of the held-out random layouts (training uses seed+k for small k and seed+1e6+k)")
parser.add_argument("--n_showers", type=int, default=6000, help="evaluation showers per layout")
parser.add_argument("--seed", type=int, default=12345, help="seed of the evaluation showers")
parser.add_argument("--name", default=None, help="output name (default: models joined by _vs_)")
args = parser.parse_args()
name = args.name or "_vs_".join(args.models)

from swgolo import config
config.start_log(f"compare_{name}")  # stdout -> log dir, stderr (errors, tracebacks) -> err dir

import json
import multiprocessing as mp
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from swgolo.evaluate import (E_EDGES, CORE_HALF_WIDTH_KM, simulate, load_model, reconstruct,
                             summarize, errorbars, final_state)
from swgolo.functions import Layouts
from swgolo.layouts import random_disk_layout

COLORS = ["#d62728", "#2ca02c", "#1f77b4", "#ff7f0e", "#9467bd"]


def test_layouts():
    """List of (label, (N, 2) layout array in metres)."""
    if args.layout:
        return [(spec.split("=", 1)[0], np.loadtxt(spec.split("=", 1)[1])) for spec in args.layout]
    out = [("rings (training layout of swgolo_cl)", np.column_stack(Layouts())),
           ("Layout_1000", np.loadtxt(config.ASSETS_DIR / "layouts/swgolo_nn/Layout_1000.txt"))]
    for run in args.runs:
        run_dir = config.RESULTS_DIR / run
        if (run_dir / "layouts").is_dir():
            layout, step = final_state(run_dir)
            out.append((f"{run}, step {step}", layout))
    rng = np.random.default_rng(args.layout_seed)
    for k in range(args.n_random):
        x, y = random_disk_layout(rng, radius=config.RANDOM_LAYOUT_RADIUS)
        out.append((f"held-out random disk #{k + 1}", np.column_stack((x, y))))
    return out


def overall(rec):
    """Median pointing error [deg] and median |dE|/E over all seen gammas."""
    keep = rec["gamma"] & (rec["r"] > 0.5)
    E = rec["E"][keep]
    return (float(np.median(rec["psi"][keep])) if keep.any() else np.nan,
            float(np.median(np.abs(rec["E_hat"][keep] - E) / E)) if keep.any() else np.nan)


def plot(rows, path):
    fig, axs = plt.subplots(len(rows), 3, figsize=(14, 4.2 * len(rows)), squeeze=False)
    n = len(args.models)
    offsets = np.linspace(-0.12, 0.12, n) if n > 1 else [0.0]
    for (a0, a1, a2), row in zip(axs, rows):
        lay = row["layout"] / 1000
        h = CORE_HALF_WIDTH_KM
        a0.add_patch(plt.Rectangle((-h, -h), 2 * h, 2 * h, color="#9ecae1", alpha=0.3, lw=0,
                                   label="evaluation shower cores"))
        a0.scatter(lay[:, 0], lay[:, 1], s=10, color="k", zorder=3, label="units")
        lim = max(2.2, np.abs(lay).max() * 1.05)
        a0.set_xlim(-lim, lim); a0.set_ylim(-lim, lim); a0.set_aspect("equal")
        a0.set_xlabel("x (km)"); a0.set_ylabel("y (km)"); a0.set_title(row["label"], fontsize=10)
        a0.legend(fontsize=8, loc="lower left")
        for m, c, off in zip(args.models, COLORS, offsets):
            errorbars(a1, row["summary"][m], "pointing_deg", c, m, off)
            errorbars(a2, row["summary"][m], "energy_rel", c, m, off)
        a1.set_yscale("log"); a1.set_xlabel("true energy (PeV)"); a1.set_ylabel("median pointing error (deg)")
        a2.set_yscale("log"); a2.set_xlabel("true energy (PeV)"); a2.set_ylabel("median |energy miss| / energy")
        a1.legend(fontsize=8); a2.legend(fontsize=8)
    axs[0, 1].set_title("Pointing error (gammas)\n" + axs[0, 1].get_title())
    axs[0, 2].set_title("Energy error (gammas)\n" + axs[0, 2].get_title())
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def main():
    t0 = time.time()
    out_dir = config.RESULTS_DIR / "compare" / name
    out_dir.mkdir(parents=True, exist_ok=True)
    models = {m: load_model(config.RESULTS_DIR / m / f"{m}.pth") for m in args.models}
    rng = np.random.default_rng(args.seed)

    rows, metrics = [], {}
    width = max(len(m) for m in args.models)
    with mp.get_context("fork").Pool(config.N_WORKERS) as pool:
        for label, layout in test_layouts():
            events, truth = simulate(layout, pool, args.n_showers, args.seed)
            print(f"\n{label}")
            row = {"label": label, "layout": layout, "summary": {}}
            metrics[label] = {"layout": layout.tolist(), "energy_bin_edges_PeV": E_EDGES.tolist()}
            for m, model in models.items():
                rec = reconstruct(model, events, truth)
                s = summarize(rec, rng)
                psi, dE = overall(rec)
                row["summary"][m] = s
                metrics[label][m] = {"median_pointing_deg": psi, "median_energy_rel": dE,
                                     **{k: (np.asarray(v).tolist() if isinstance(v, tuple) else v)
                                        for k, v in s.items()}}
                print(f"  {m:<{width}}  pointing {psi:6.2f} deg   energy miss {100 * dE:5.1f}%   "
                      f"seen gammas {s['n_gamma_seen']}/{s['n_gamma']}")
            rows.append(row)

    fig_path = out_dir / f"{name}.png"
    plot(rows, fig_path)
    (out_dir / f"{name}.json").write_text(json.dumps(metrics, indent=2))
    print(f"\nfigure: {fig_path}\nmetrics: {out_dir / (name + '.json')}")
    print(f"--- {time.time() - t0:.0f} seconds ---")


if __name__ == "__main__":
    main()
