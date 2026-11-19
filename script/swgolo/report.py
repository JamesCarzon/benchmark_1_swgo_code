"""Summarize SWGOLO optimization runs in the style of Dorigo et al. Fig. 330_3200_3.

For each run, compares the starting layout (with the originally trained network) to the
final layout (with the network fine-tuned during optimization), on the same simulated
showers. One row per run:

    layout map | distance from centre | pointing error vs energy | energy error vs energy | score vs step

Starting positions are red, final positions green.

Evaluation showers follow the training distribution of the network (gamma and proton
1:1, energy uniform in 0.1-10 PeV, cores within +-1 km, polar angle <= 15 deg). Only gamma
showers the array sees (reconstructability > 0.5) enter the resolution panels.

Usage:
    python report.py --model_path <results>/swgolo/swgolo_cl/swgolo_cl.pth \
        --run swgolo_cl_rings=<assets>/layouts/swgolo_nn/Layout_rings.txt \
        --run swgolo_cl_l1000=<assets>/layouts/swgolo_nn/Layout_1000.txt
"""

import argparse
import json
import multiprocessing as mp
import re
import time
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
parser.add_argument("--model_path", required=True, help="network trained before optimization (.pth)")
parser.add_argument("--run", action="append", required=True, metavar="NAME=INITIAL_LAYOUT",
                    help="optimization run (folder under <results>/swgolo) and its starting layout; repeatable")
parser.add_argument("--n_showers", type=int, default=6000, help="evaluation showers per layout")
parser.add_argument("--seed", type=int, default=12345, help="seed of the evaluation showers")
parser.add_argument("--name", default="baseline", help="report name; output goes to <results>/swgolo/report/<name>")
args = parser.parse_args()

from swgolo import config
config.start_log(f"report_{args.name}")  # stdout -> log dir, stderr (errors, tracebacks) -> err dir

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from swgolo.evaluate import (E_EDGES, CORE_HALF_WIDTH_KM, simulate, load_model, reconstruct,
                             summarize, errorbars, final_state)

RED, GREEN = "#d62728", "#2ca02c"


# ---------------------------------------------------------------- figure

def plot(rows, path):
    fig, axs = plt.subplots(len(rows), 5, figsize=(22, 4.4 * len(rows)), squeeze=False)
    for ax_row, row in zip(axs, rows):
        a0, a1, a2, a3, a4 = ax_row
        ini, fin = row["initial_layout"] / 1000, row["final_layout"] / 1000
        h = CORE_HALF_WIDTH_KM
        a0.add_patch(plt.Rectangle((-h, -h), 2 * h, 2 * h, color="#9ecae1", alpha=0.3, lw=0,
                                   label="evaluation shower cores"))
        a0.plot(np.c_[ini[:, 0], fin[:, 0]].T, np.c_[ini[:, 1], fin[:, 1]].T, color="0.6", lw=0.6)
        a0.scatter(ini[:, 0], ini[:, 1], s=28, color=RED, label="start", zorder=3)
        a0.scatter(fin[:, 0], fin[:, 1], s=10, color=GREEN, label=f"final (step {row['step']})", zorder=4)
        lim = max(3.2, np.abs(np.r_[ini, fin]).max() * 1.05)
        a0.set_xlim(-lim, lim); a0.set_ylim(-lim, lim); a0.set_aspect("equal")
        a0.set_xlabel("x (km)"); a0.set_ylabel(f"{row['name']}\n\ny (km)"); a0.legend(fontsize=8, loc="lower left")

        r_ini, r_fin = np.hypot(*ini.T), np.hypot(*fin.T)
        bins = np.linspace(0, max(r_ini.max(), r_fin.max()) * 1.05, 25)
        a1.hist(r_ini, bins, histtype="step", lw=2, color=RED, label="start")
        a1.hist(r_fin, bins, histtype="step", lw=2, color=GREEN, label="final")
        a1.set_xlabel("distance from centre (km)"); a1.set_ylabel("units"); a1.legend(fontsize=8)

        errorbars(a2, row["start"], "pointing_deg", RED, "start", -0.08)
        errorbars(a2, row["final"], "pointing_deg", GREEN, "final", 0.08)
        a2.set_yscale("log"); a2.set_xlabel("true energy (PeV)"); a2.set_ylabel("median pointing error (deg)")
        a2.legend(fontsize=8)

        errorbars(a3, row["start"], "energy_rel", RED, "start", -0.08)
        errorbars(a3, row["final"], "energy_rel", GREEN, "final", 0.08)
        a3.set_yscale("log"); a3.set_xlabel("true energy (PeV)"); a3.set_ylabel("median |energy miss| / energy")
        a3.legend(fontsize=8)

        u = row["utility"]
        if len(u):
            steps = np.arange(1, len(u) + 1)
            a4.plot(steps, u, "o", ms=2.5, color="0.4", label="score")
            if len(u) >= 5:
                k = 5
                a4.plot(steps[k - 1:], np.convolve(u, np.ones(k) / k, "valid"), color="k", lw=2,
                        label=f"{k}-step mean")
        a4.set_xlabel("optimization step"); a4.set_ylabel("total score"); a4.legend(fontsize=8)

    for ax, title in zip(axs[0], ["Layout (red: start, green: final)", "Distance from centre",
                                  "Pointing error (gammas)", "Energy error (gammas)", "Score during optimization"]):
        ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ---------------------------------------------------------------- main

def main():
    t0 = time.time()
    out_dir = config.RESULTS_DIR / "report" / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    model0 = load_model(args.model_path)

    rows, metrics = [], {}
    with mp.get_context("fork").Pool(config.N_WORKERS) as pool:
        for spec in args.run:
            name, layout_path = spec.split("=", 1)
            run_dir = config.RESULTS_DIR / name
            initial = np.loadtxt(layout_path)
            final, step = final_state(run_dir)
            model_f = load_model(run_dir / "checkpoint.pth")
            utility_file = run_dir / f"utility_{name}.txt"
            utility = np.atleast_1d(np.loadtxt(utility_file)) if utility_file.exists() else np.array([])

            print(f"{name}: simulating {args.n_showers} showers on the start and final (step {step}) layouts")
            start = summarize(reconstruct(model0, *simulate(initial, pool, args.n_showers, args.seed)), rng)
            fin = summarize(reconstruct(model_f, *simulate(final, pool, args.n_showers, args.seed)), rng)
            rows.append({"name": name, "initial_layout": initial, "final_layout": final, "step": step,
                         "start": start, "final": fin, "utility": utility})

            def js(s):
                return {k: (np.asarray(v).tolist() if isinstance(v, tuple) else v) for k, v in s.items()}
            metrics[name] = {"initial_layout": str(layout_path), "final_step": step,
                             "energy_bin_edges_PeV": E_EDGES.tolist(),
                             "start": js(start), "final": js(fin),
                             "utility_first": float(utility[0]) if len(utility) else None,
                             "utility_last": float(utility[-1]) if len(utility) else None}
            print(f"  seen gammas: start {start['n_gamma_seen']}/{start['n_gamma']}, "
                  f"final {fin['n_gamma_seen']}/{fin['n_gamma']}")

    fig_path = out_dir / f"{args.name}.png"
    plot(rows, fig_path)
    (out_dir / f"{args.name}.json").write_text(json.dumps(metrics, indent=2))
    print(f"figure: {fig_path}\nmetrics: {out_dir / (args.name + '.json')}")
    print(f"--- {time.time() - t0:.0f} seconds ---")


if __name__ == "__main__":
    main()
