"""Shared evaluation helpers: simulate showers on a layout, reconstruct them with a
network, and summarize pointing and energy resolution per energy bin.

Evaluation showers follow the networks' training distribution (``SWGOopt=False``):
gamma and proton 1:1, energy uniform in 0.1-10 PeV, cores within +-1 km, polar angle
<= 15 deg. Importing this module sets ``swgolo.functions.SWGOopt = False``.
"""

import re

import numpy as np
import torch

import swgolo.functions as functions
functions.SWGOopt = False  # evaluate on the network's training distribution
from swgolo.functions import (GenerateShowers, Nunits, Reconstruction, DenormalizeLabels,
                              reconstructability)

E_EDGES = np.linspace(0.1, 10.0, 11)  # 10 energy bins [PeV]
CORE_HALF_WIDTH_KM = 1.0              # cores of evaluation showers (training distribution)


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


def simulate(layout, pool, n_showers, seed, chunk=250):
    """Simulate n_showers showers on layout (an (N, 2) array, metres) on a process pool.
    Chunk k uses seed + k, so with equal n_showers and seed every layout sees the same showers."""
    sizes = [chunk] * (n_showers // chunk) + ([n_showers % chunk] if n_showers % chunk else [])
    jobs = [(n, seed + k, layout[:, 0], layout[:, 1]) for k, n in enumerate(sizes)]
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


def errorbars(ax, summary, key, color, label, offset):
    centres = 0.5 * (E_EDGES[:-1] + E_EDGES[1:])
    med, lo, hi = summary[key]
    ax.errorbar(centres + offset, med, yerr=[med - lo, hi - med], xerr=0.5 * np.diff(E_EDGES),
                fmt="o", ms=3.5, lw=1.2, color=color, label=label)



def final_state(run_dir):
    """Last saved layout of an optimization run and its step number."""
    layouts = sorted((run_dir / "layouts").glob("Layout_*.txt"),
                     key=lambda p: int(re.search(r"(\d+)", p.stem).group(1)))
    if not layouts:
        raise FileNotFoundError(f"no layouts in {run_dir / 'layouts'}")
    return np.loadtxt(layouts[-1]), int(re.search(r"(\d+)", layouts[-1].stem).group(1))
