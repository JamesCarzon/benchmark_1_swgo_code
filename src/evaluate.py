"""Shared evaluation helpers: simulate showers on a layout, reconstruct them with a
network, and summarize pointing and energy resolution per energy bin.

Showers come from ``functions.simulate_showers``. By default they follow the networks'
training distribution (``mode="train"``: gamma and proton 1:1, energy log-uniform in
0.1-10 PeV); ``simulate(..., opt=True)`` uses the optimizer's shower mix instead
(``mode="opt"``: gamma and proton 1:1, energy ~ E^-2.7). In both, zenith angles reach
65 deg and cores fall within 2 km of some unit, so the core region depends on the layout.
"""

import re

import numpy as np
import torch

from functions import (simulate_showers, Nunits, DenormalizeLabels,
                       reconstructability, U_PR, U_E, U_TH)

E_EDGES = np.linspace(0.1, 10.0, 11)  # 10 energy bins [PeV]
E_EDGES_LOG = np.geomspace(0.1, 10.0, 9)  # 8 log-spaced energy bins [PeV], for the optimizer's mix


# ---------------------------------------------------------------- simulation

def _simulate(job):
    """Simulate n showers on layout (x, y) with a fixed seed; return arrays."""
    n, seed, x, y, opt = job
    torch.set_num_threads(1)  # this runs in a worker process
    with torch.no_grad():
        Ne, Nm, Te, Tm, x0, y0, E, th, ph, proton, area = simulate_showers(
            x, y, n, mode="opt" if opt else "train", rng=np.random.default_rng(seed))
    pos = np.broadcast_to(np.column_stack((x, y)), (n, len(x), 2))
    events = np.concatenate((pos, torch.stack((Ne, Nm, Te, Tm), dim=2).numpy()), axis=2).astype(np.float32)
    # x0, y0, E, theta, phi, is_proton, area [m^2] of the region the cores were drawn in
    truth = np.column_stack((x0, y0, E, th, ph, proton, np.full(n, area))).astype(np.float32)
    return events, truth


def simulate(layout, pool, n_showers, seed, chunk=250, opt=False):
    """Simulate n_showers showers on layout (an (N, 2) array, metres) on a process pool.
    Chunk k uses seed + k, so with equal n_showers and seed every layout sees the same
    primaries, energies and directions (the cores depend on the layout).
    opt=True uses the optimizer's shower mix."""
    sizes = [chunk] * (n_showers // chunk) + ([n_showers % chunk] if n_showers % chunk else [])
    jobs = [(n, seed + k, layout[:, 0], layout[:, 1], opt) for k, n in enumerate(sizes)]
    parts = pool.map(_simulate, jobs)
    return np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])


# ---------------------------------------------------------------- reconstruction

from models import load_model  # noqa: E402,F401  (re-exported for the scripts)


def reconstruct(model, events, truth, batch=2000):
    """Return per-shower true/guessed energy and polar angle, pointing error [deg],
    reconstructability, and true core position."""
    with torch.no_grad():
        ev = torch.tensor(events)
        out = torch.cat([model(b.reshape(len(b), -1)) for b in ev.split(batch)])
        E_hat, th_hat, ph_hat = DenormalizeLabels(out[:, 2], out[:, 3], out[:, 4], out[:, 5])
        r = reconstructability(ev[:, :, 2])
    E, th, ph = truth[:, 2], truth[:, 3], truth[:, 4]
    th_hat, ph_hat = th_hat.numpy(), ph_hat.numpy()
    # angle between true and guessed directions
    cos_psi = (np.sin(th) * np.sin(th_hat) * np.cos(ph - ph_hat) + np.cos(th) * np.cos(th_hat))
    psi = np.degrees(np.arccos(np.clip(cos_psi, -1.0, 1.0)))
    return {"E": E, "E_hat": E_hat.numpy(), "theta": th, "theta_hat": th_hat, "psi": psi,
            "r": r.numpy(), "gamma": truth[:, 5] == 0, "x0": truth[:, 0], "y0": truth[:, 1],
            "area": truth[:, 6]}


def binned(values, E, rng, n_boot=200, edges=E_EDGES):
    """Median of values per energy bin, with a bootstrap 68% interval."""
    med, lo, hi = [], [], []
    for a, b in zip(edges[:-1], edges[1:]):
        v = values[(E >= a) & (E < b)]
        if len(v) < 10:
            med.append(np.nan); lo.append(np.nan); hi.append(np.nan); continue
        boots = np.median(rng.choice(v, size=(n_boot, len(v))), axis=1)
        med.append(np.median(v)); lo.append(np.percentile(boots, 16)); hi.append(np.percentile(boots, 84))
    return np.array(med), np.array(lo), np.array(hi)


def summarize(rec, rng, edges=E_EDGES):
    keep = rec["gamma"] & (rec["r"] > 0.5)
    E = rec["E"][keep]
    rel_E = np.abs(rec["E_hat"][keep] - E) / E
    return {
        "n_gamma": int(rec["gamma"].sum()),
        "n_gamma_seen": int(keep.sum()),
        "fraction_seen": float(rec["r"].mean()),
        "pointing_deg": binned(rec["psi"][keep], E, rng, edges=edges),
        "energy_rel": binned(rel_E, E, rng, edges=edges),
        "median_pointing_deg": float(np.median(rec["psi"][keep])) if keep.any() else float("nan"),
        "median_energy_rel": float(np.median(rel_E)) if keep.any() else float("nan"),
    }


def errorbars(ax, summary, key, color, label, offset, edges=E_EDGES, **kw):
    centres = 0.5 * (edges[:-1] + edges[1:])
    med, lo, hi = summary[key]
    style = dict(fmt="o", ms=3.5, lw=1.2, color=color, label=label)
    style.update(kw)
    ax.errorbar(centres + offset, med, yerr=[med - lo, hi - med], xerr=0.5 * np.diff(edges), **style)


def log_if_data(ax):
    """Log y axis, unless the panel has no positive values (e.g. too few seen gammas
    per energy bin), which matplotlib cannot log-scale."""
    ys = [np.asarray(l.get_ydata(), float) for l in ax.get_lines()]
    if any((y[np.isfinite(y)] > 0).any() for y in ys):
        ax.set_yscale("log")
    else:
        ax.text(0.5, 0.5, "too few seen gammas per energy bin", ha="center", va="center",
                transform=ax.transAxes, fontsize=8, color="0.4")


# ---------------------------------------------------------------- score on test showers

SCORE_PARTS = ("seen", "energy", "direction")


def score(rec, idx=None):
    """The optimizer's score on a set of showers, computed exactly as optimization.py
    does: total = U_PR / sqrt(density) + U_E + 1e-2 * U_TH, where density is the number
    of showers over the area of the region their cores were drawn in. idx selects
    (resamples) showers."""
    idx = slice(None) if idx is None else idx
    t = {k: torch.as_tensor(np.asarray(rec[k])[idx]) for k in ("r", "E", "E_hat", "theta", "theta_hat", "area")}
    n = len(t["r"])
    density = n / t["area"].double().mean()
    parts = {"seen": (U_PR(t["r"]) / torch.sqrt(density)).item(),
             "energy": U_E(t["E_hat"], t["E"], t["r"]).item(),
             "direction": (1e-2 * U_TH(t["theta_hat"], t["theta"], t["r"])).item()}
    parts["total"] = sum(parts[k] for k in SCORE_PARTS)
    return parts


def score_change(rec_start, rec_final, rng, n_boot=200):
    """Score at start and final on the same test showers, and the change, with a paired
    bootstrap 68% interval over showers."""
    start, final = score(rec_start), score(rec_final)
    n = len(rec_start["r"])
    boots = {k: [] for k in ("total",) + SCORE_PARTS}
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        a, b = score(rec_start, idx), score(rec_final, idx)
        for k in boots:
            boots[k].append(b[k] - a[k])
    change = {k: (final[k] - start[k], float(np.percentile(v, 16)), float(np.percentile(v, 84)))
              for k, v in boots.items()}
    return {"start": start, "final": final, "change": change}


def final_state(run_dir):
    """Last saved layout of an optimization run and its step number."""
    layouts = sorted((run_dir / "layouts").glob("Layout_*.txt"),
                     key=lambda p: int(re.search(r"(\d+)", p.stem).group(1)))
    if not layouts:
        raise FileNotFoundError(f"no layouts in {run_dir / 'layouts'}")
    return np.loadtxt(layouts[-1]), int(re.search(r"(\d+)", layouts[-1].stem).group(1))
