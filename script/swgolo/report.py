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

import swgolo.functions as functions
functions.SWGOopt = False  # evaluate on the network's training distribution
from swgolo.functions import (GenerateShowers, Nunits, Reconstruction, DenormalizeLabels,
                              reconstructability)

E_EDGES = np.linspace(0.1, 10.0, 11)  # 10 energy bins [PeV]
CORE_HALF_WIDTH_KM = 1.0              # cores of evaluation showers (training distribution)
RED, GREEN = "#d62728", "#2ca02c"


# ---------------------------------------------------------------- simulation

def _simulate(job):
    """Simulate n showers on layout (x, y) with a fixed seed; return arrays."""
    n, seed, x, y = job
    torch.set_num_threads(1)
    np.random.seed(seed)
    torch.manual_seed(seed)
    x = torch.tensor(x, dtype=torch.float32)
    y = torch.tensor(y, dtype=torch.float32)
    events = np.zeros((n, Nunits, 6), dtype=np.float32)
    truth = np.zeros((n, 6), dtype=np.float32)  # x0, y0, E, theta, phi, is_proton
    with torch.no_grad():
        for i in range(n):
            Ne, Nm, Te, Tm, x0, y0, E, th, ph, kind = GenerateShowers(x, y)
            events[i] = np.column_stack((x, y, Ne, Nm, Te, Tm))
            truth[i] = [x0.item(), y0.item(), E.item(), th.item(), ph.item(), kind == "h"]
    return events, truth


def simulate(layout, pool, chunk=250):
    """Simulate args.n_showers showers on layout. The same seeds are used for every
    layout, so every layout sees the same showers."""
    sizes = [chunk] * (args.n_showers // chunk) + ([args.n_showers % chunk] if args.n_showers % chunk else [])
    jobs = [(n, args.seed + k, layout[:, 0], layout[:, 1]) for k, n in enumerate(sizes)]
    parts = pool.map(_simulate, jobs)
    return np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])


# ---------------------------------------------------------------- reconstruction

def load_model(path):
    state = torch.load(path, map_location="cpu")
    state = state.get("model_state_dict", state)
    model = Reconstruction()
    model.load_state_dict(state)
    model.eval()
    return model


def reconstruct(model, events, truth):
    """Return per-shower true/guessed energy, pointing error [deg], and reconstructability."""
    with torch.no_grad():
        ev = torch.tensor(events)
        out = model(ev.view(len(ev), -1))
        E_hat, th_hat, ph_hat = DenormalizeLabels(out[:, 2], out[:, 3], out[:, 4], out[:, 5])
        r = reconstructability(ev[:, :, 2])
    E, th, ph = truth[:, 2], truth[:, 3], truth[:, 4]
    th_hat, ph_hat = th_hat.numpy(), ph_hat.numpy()
    # angle between true and guessed directions
    cos_psi = (np.sin(th) * np.sin(th_hat) * np.cos(ph - ph_hat) + np.cos(th) * np.cos(th_hat))
    psi = np.degrees(np.arccos(np.clip(cos_psi, -1.0, 1.0)))
    return {"E": E, "E_hat": E_hat.numpy(), "psi": psi, "r": r.numpy(), "gamma": truth[:, 5] == 0}


def binned(values, E, rng, n_boot=200):
    """Median of values per energy bin, with a bootstrap 68% interval."""
    med, lo, hi = [], [], []
    for a, b in zip(E_EDGES[:-1], E_EDGES[1:]):
        v = values[(E >= a) & (E < b)]
        if len(v) < 10:
            med.append(np.nan); lo.append(np.nan); hi.append(np.nan); continue
        boots = np.median(rng.choice(v, size=(n_boot, len(v))), axis=1)
        med.append(np.median(v)); lo.append(np.percentile(boots, 16)); hi.append(np.percentile(boots, 84))
    return np.array(med), np.array(lo), np.array(hi)


def summarize(rec, rng):
    keep = rec["gamma"] & (rec["r"] > 0.5)
    E = rec["E"][keep]
    rel_E = np.abs(rec["E_hat"][keep] - E) / E
    return {
        "n_gamma": int(rec["gamma"].sum()),
        "n_gamma_seen": int(keep.sum()),
        "fraction_seen": float(rec["r"].mean()),
        "pointing_deg": binned(rec["psi"][keep], E, rng),
        "energy_rel": binned(rel_E, E, rng),
    }


# ---------------------------------------------------------------- run files

def final_state(run_dir):
    layouts = sorted((run_dir / "layouts").glob("Layout_*.txt"),
                     key=lambda p: int(re.search(r"(\d+)", p.stem).group(1)))
    if not layouts:
        raise FileNotFoundError(f"no layouts in {run_dir / 'layouts'}")
    return np.loadtxt(layouts[-1]), int(re.search(r"(\d+)", layouts[-1].stem).group(1))


# ---------------------------------------------------------------- figure

def errorbars(ax, summary, key, color, label, offset):
    centres = 0.5 * (E_EDGES[:-1] + E_EDGES[1:])
    med, lo, hi = summary[key]
    ax.errorbar(centres + offset, med, yerr=[med - lo, hi - med], xerr=0.5 * np.diff(E_EDGES),
                fmt="o", ms=3.5, lw=1.2, color=color, label=label)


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
            start = summarize(reconstruct(model0, *simulate(initial, pool)), rng)
            fin = summarize(reconstruct(model_f, *simulate(final, pool)), rng)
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
