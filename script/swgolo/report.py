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

Suite mode (--suite PREFIX --nets ... --starts ...) judges the runs PREFIX_<net>_<start>,
each optimized with its network held fixed, on one held-out set of test showers from the
optimizer's own mix (energy ~ E^-2.7, cores within +-3 km). For every run, start and final
layouts are reconstructed with that run's network, and the optimizer's score (seen +
energy + direction) is computed on the test showers, with a paired bootstrap interval for
the change. One row per starting layout:

    layouts | score per step (optimizer's batches) | score change on test showers |
    pointing error vs energy | energy error vs energy

    python report.py --suite suite --nets swgolo_cl swgolo_cl_disk swgolo_ds_disk \
        --starts rings hex2km l1000
"""

import argparse
import json
import multiprocessing as mp
import re
import time
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
parser.add_argument("--model_path", help="network trained before optimization (.pth)")
parser.add_argument("--run", action="append", metavar="NAME=INITIAL_LAYOUT",
                    help="optimization run (folder under <results>/swgolo) and its starting layout; repeatable")
parser.add_argument("--n_showers", type=int, default=None,
                    help="evaluation showers per layout (default: 6000; suite mode: 20000)")
parser.add_argument("--seed", type=int, default=None,
                    help="seed of the evaluation showers (default: 12345; suite mode: 7*10**8, "
                         "unused by any training or optimization)")
parser.add_argument("--name", default=None,
                    help="report name; output goes to <results>/swgolo/report/<name> "
                         "(default: baseline; suite mode: the suite prefix)")
parser.add_argument("--suite", metavar="PREFIX", help="judge the runs PREFIX_<net>_<start> (see above)")
parser.add_argument("--nets", nargs="+", help="suite mode: network names (<results>/swgolo/NET/NET.pth)")
parser.add_argument("--starts", nargs="+", help="suite mode: starting layout names or files")
args = parser.parse_args()
if args.suite:
    if not (args.nets and args.starts):
        parser.error("--suite needs --nets and --starts")
    args.n_showers = args.n_showers or 20000
    args.seed = 7 * 10**8 if args.seed is None else args.seed
    args.name = args.name or args.suite
else:
    if not (args.model_path and args.run):
        parser.error("--model_path and --run are required (or use --suite)")
    args.n_showers = args.n_showers or 6000
    args.seed = 12345 if args.seed is None else args.seed
    args.name = args.name or "baseline"

from swgolo import config
config.start_log(f"report_{args.name}")  # stdout -> log dir, stderr (errors, tracebacks) -> err dir

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from swgolo.evaluate import (E_EDGES, E_EDGES_LOG, CORE_HALF_WIDTH_KM, SCORE_PARTS, simulate,
                             load_model, reconstruct, summarize, errorbars, final_state,
                             score_change)
from swgolo.layouts import start_layout_path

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


# ---------------------------------------------------------------- suite mode

NET_COLORS = ["#1f77b4", "#ff7f0e", "#9467bd", "#2ca02c", "#8c564b"]


def plot_suite(cells, path):
    nets, starts = args.nets, args.starts
    fig, axs = plt.subplots(len(starts), 5, figsize=(26, 4.8 * len(starts)), squeeze=False)
    for (a0, a1, a2, a3, a4), start in zip(axs, starts):
        ini = cells[(nets[0], start)]["initial_layout"] / 1000
        h = 3.0
        a0.add_patch(plt.Rectangle((-h, -h), 2 * h, 2 * h, fill=False, ls=":", color="0.5",
                                   label="test shower cores"))
        a0.scatter(ini[:, 0], ini[:, 1], s=40, color=RED, label="start", zorder=3)
        for net, c in zip(nets, NET_COLORS):
            fin = cells[(net, start)]["final_layout"] / 1000
            a0.scatter(fin[:, 0], fin[:, 1], s=9, color=c, label=f"final: {net}", zorder=4)
        a0.set_xlim(-3.3, 3.3); a0.set_ylim(-3.3, 3.3); a0.set_aspect("equal")
        a0.set_xlabel("x (km)"); a0.set_ylabel(f"start: {start}\n\ny (km)"); a0.legend(fontsize=7, loc="lower left")

        for net, c in zip(nets, NET_COLORS):
            u = cells[(net, start)]["utility"]
            if len(u):
                steps = np.arange(1, len(u) + 1)
                a1.plot(steps, u, ".", ms=2, color=c, alpha=0.4)
                if len(u) >= 5:
                    a1.plot(steps[4:], np.convolve(u, np.ones(5) / 5, "valid"), color=c, lw=1.8, label=net)
        a1.set_xlabel("optimization step"); a1.set_ylabel("score on the optimizer's batch"); a1.legend(fontsize=7)

        keys = ("total",) + SCORE_PARTS
        width = 0.8 / len(nets)
        for i, (net, c) in enumerate(zip(nets, NET_COLORS)):
            ch = cells[(net, start)]["score"]["change"]
            pos = np.arange(len(keys)) + (i - (len(nets) - 1) / 2) * width
            val = np.array([ch[k][0] for k in keys])
            err = np.array([[ch[k][0] - ch[k][1] for k in keys], [ch[k][2] - ch[k][0] for k in keys]])
            a2.bar(pos, val, width, color=c, label=net)
            a2.errorbar(pos, val, yerr=err, fmt="none", ecolor="k", lw=1)
        a2.axhline(0, color="k", lw=0.8)
        a2.set_xticks(np.arange(len(keys))); a2.set_xticklabels(keys)
        a2.set_ylabel("score change on test showers (final - start)"); a2.legend(fontsize=7)

        for i, (net, c) in enumerate(zip(nets, NET_COLORS)):
            cell = cells[(net, start)]
            for ax, key in ((a3, "pointing_deg"), (a4, "energy_rel")):
                errorbars(ax, cell["start_res"], key, c, None, 0, edges=E_EDGES_LOG,
                          mfc="white", ls="none", alpha=0.7)
                errorbars(ax, cell["final_res"], key, c, net, 0, edges=E_EDGES_LOG)
        for ax, lab in ((a3, "median pointing error (deg)"), (a4, "median |energy miss| / energy")):
            ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("true energy (PeV)"); ax.set_ylabel(lab)
            ax.legend(fontsize=7, title="open: start, filled: final", title_fontsize=7)

    for ax, title in zip(axs[0], ["Layouts (red: start)", "Score during optimization",
                                  "Score change on held-out test showers", "Pointing error (seen gammas)",
                                  "Energy error (seen gammas)"]):
        ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def suite_main():
    t0 = time.time()
    out_dir = config.RESULTS_DIR / "report" / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    print(f"suite {args.suite}: nets {args.nets}, starts {args.starts}, "
          f"{args.n_showers} test showers (optimizer's mix), seed {args.seed}")

    def js(x):
        if isinstance(x, dict):
            return {k: js(v) for k, v in x.items()}
        if isinstance(x, (tuple, list, np.ndarray)):
            return np.asarray(x).tolist()
        return x

    cells, metrics = {}, {}
    with mp.get_context("fork").Pool(config.N_WORKERS) as pool:
        for start in args.starts:
            initial = np.loadtxt(start_layout_path(start))
            test_start = simulate(initial, pool, args.n_showers, args.seed, opt=True)
            for net in args.nets:
                name = f"{args.suite}_{net}_{start}"
                run_dir = config.RESULTS_DIR / name
                final, step = final_state(run_dir)
                model = load_model(run_dir / "checkpoint.pth")  # the run's network (held fixed)
                rec0 = reconstruct(model, *test_start)
                rec1 = reconstruct(model, *simulate(final, pool, args.n_showers, args.seed, opt=True))
                sc = score_change(rec0, rec1, rng)
                utility_file = run_dir / f"utility_{name}.txt"
                utility = np.atleast_1d(np.loadtxt(utility_file)) if utility_file.exists() else np.array([])
                cell = {"initial_layout": initial, "final_layout": final, "step": step, "score": sc,
                        "utility": utility,
                        "start_res": summarize(rec0, rng, edges=E_EDGES_LOG),
                        "final_res": summarize(rec1, rng, edges=E_EDGES_LOG)}
                cells[(net, start)] = cell
                metrics[name] = js({"net": net, "start": start, "final_step": step,
                                    "score": sc, "start_resolution": cell["start_res"],
                                    "final_resolution": cell["final_res"],
                                    "energy_bin_edges_PeV": E_EDGES_LOG})
                print(f"  {name}: done ({time.time() - t0:.0f} s)")

    print(f"\nScore change on {args.n_showers} held-out test showers (final - start), "
          f"68% interval; median pointing error and |dE|/E of seen gammas, start -> final")
    w = max(len(n) for n in args.nets)
    for start in args.starts:
        print(f"\nstart: {start}")
        for net in args.nets:
            c = cells[(net, start)]
            ch = c["score"]["change"]
            parts = "  ".join(f"{k} {ch[k][0]:+9.1f}" for k in SCORE_PARTS)
            print(f"  {net:<{w}}  total {ch['total'][0]:+9.1f} [{ch['total'][1]:+.1f}, {ch['total'][2]:+.1f}]  "
                  f"({parts})  pointing {c['start_res']['median_pointing_deg']:.2f} -> "
                  f"{c['final_res']['median_pointing_deg']:.2f} deg  energy "
                  f"{c['start_res']['median_energy_rel']:.2f} -> {c['final_res']['median_energy_rel']:.2f}")

    fig_path = out_dir / f"{args.name}.png"
    plot_suite(cells, fig_path)
    (out_dir / f"{args.name}.json").write_text(json.dumps(metrics, indent=2))
    print(f"\nfigure: {fig_path}\nmetrics: {out_dir / (args.name + '.json')}")
    print(f"--- {time.time() - t0:.0f} seconds ---")


if __name__ == "__main__":
    suite_main() if args.suite else main()
