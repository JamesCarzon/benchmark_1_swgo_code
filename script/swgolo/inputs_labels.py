import argparse

parser = argparse.ArgumentParser(description="Generate SWGOLO training and validation showers.")
parser.add_argument("--layouts", choices=["rings", "disk"], default="rings",
                    help="rings: every shower uses the ring layout Layouts() (SWGOLO default); "
                         "disk: every shower gets its own random layout, 90 units uniform in a "
                         "disk of radius random_layout_radius from config.ini")
parser.add_argument("--name", default="",
                    help="dataset name; output goes to <data>/swgolo/<name> (default: <data>/swgolo)")
args = parser.parse_args()

from swgolo import config
config.start_log("inputs_labels" + (f"_{args.name}" if args.name else ""))  # stdout -> log dir, stderr -> err dir

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import time
import copy
import warnings
import matplotlib.patches as patches
import sys
import time
from pathlib import Path
from matplotlib import colors
from matplotlib.colors import LogNorm
from matplotlib.colors import Normalize
from torch.utils.data import TensorDataset, DataLoader
from swgolo.functions import *
from swgolo.layouts import random_disk_layout

import multiprocessing as mp

out_dir = config.DATA_DIR / args.name if args.name else config.DATA_DIR
out_dir.mkdir(parents=True, exist_ok=True)

x, y = Layouts()
x = torch.tensor(x, dtype = torch.float32)
y = torch.tensor(y, dtype = torch.float32)


def sample_layout(layout_rng):
    """Layout for one shower: the fixed rings, or a fresh random disk layout."""
    if args.layouts == "rings":
        return x, y
    xr, yr = random_disk_layout(layout_rng, radius=config.RANDOM_LAYOUT_RADIUS)
    return torch.from_numpy(xr), torch.from_numpy(yr)


def generate(n, seed):
    """Simulate n showers; returns (inputs, labels).

    Each call seeds numpy and torch, so a chunk is reproducible from its seed. Random
    layouts come from a separate generator seeded with the same seed, so the shower
    draws (type, energy, direction, core, noise) match the rings dataset of that seed.
    """
    torch.set_num_threads(1)
    np.random.seed(seed)
    torch.manual_seed(seed)
    layout_rng = np.random.default_rng(seed)

    inputs = torch.zeros((n, Nunits, 6))
    labels = torch.zeros((n, 7))

    for i in range(n):
        x, y = sample_layout(layout_rng)
        Ne, Nm, Te, Tm, x0, y0, E, theta, phi, shower_type = GenerateShowers(x, y)

        #Normalize the Labels:
        E_norm, theta_norm, sin, cos = NormalizeLabels(E, theta, phi)
        x0 = x0 / 5000 #[km]
        y0 = y0 / 5000 #[km]
        shower_value = shower_converter(shower_type)

        input_vector = np.column_stack((x, y, Ne, Nm, Te, Tm))

        inputs[i] = torch.tensor(input_vector, dtype = torch.float32)
        labels[i] = torch.tensor([x0, y0, E_norm, theta_norm, sin, cos, shower_value], dtype = torch.float32)

    return inputs, labels


def _generate(job):
    return generate(*job)


def generate_parallel(n, seed, name, pool, chunk = 1000):
    """Split n showers into chunks with seeds seed, seed+1, ... and run them on the pool."""
    sizes = [chunk] * (n // chunk) + ([n % chunk] if n % chunk else [])
    jobs = [(size, seed + k) for k, size in enumerate(sizes)]
    parts = []
    done = 0
    for part in pool.imap(_generate, jobs):
        parts.append(part)
        done += len(part[0])
        print(f"{name}: {done}/{n} showers ({100 * done // n}%), {time.time() - t0:.0f} s")
    return torch.cat([p[0] for p in parts]), torch.cat([p[1] for p in parts])


def plot_example_layouts(path, seed, k=9):
    """Draw the first k layouts of the training chunk with this seed."""
    rng = np.random.default_rng(seed)
    fig, axes = plt.subplots(3, 3, figsize=(9, 9), sharex=True, sharey=True)
    lim = 1.05 * config.RANDOM_LAYOUT_RADIUS / 1000
    for ax in axes.flat:
        lx, ly = sample_layout(rng)
        ax.add_patch(patches.Rectangle((-1, -1), 2, 2, color="lightblue", alpha=0.4, lw=0))
        ax.scatter(lx / 1000, ly / 1000, s=8, color="#d62728")
        ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal")
    fig.suptitle(f"First {k} training layouts ({args.layouts}); blue: shower cores")
    fig.supxlabel("x (km)"); fig.supylabel("y (km)")
    fig.savefig(path, dpi=100); plt.close(fig)


t0 = time.time()
print(f"Generating {Nevents} training and {Nvalidation} validation showers "
      f"on {config.N_WORKERS} processes, seed {config.SEED}, layouts: {args.layouts}, "
      f"output: {out_dir}")
if args.layouts != "rings":
    plot_example_layouts(out_dir / "example_layouts.png", config.SEED)

# Training and validation chunks use disjoint seed ranges.
with mp.get_context("fork").Pool(config.N_WORKERS) as pool:
    inputs, labels = generate_parallel(Nevents, config.SEED, "training", pool)
    torch.save(inputs, out_dir / "inputs.pt")
    torch.save(labels, out_dir / "labels.pt")

    inputs_val, labels_val = generate_parallel(Nvalidation, config.SEED + 10**6, "validation", pool)
    torch.save(inputs_val, out_dir / "inputs_val.pt")
    torch.save(labels_val, out_dir / "labels_val.pt")

print("--- %s seconds ---" % (time.time() - t0))
print(f"training and validation sets saved to {out_dir}")
