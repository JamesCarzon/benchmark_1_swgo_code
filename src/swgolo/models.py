"""Reconstruction networks and a loader that recognizes them from their saved weights.

Both networks take SWGOLO's flat input of shape (B, N*6), with six features per unit
(x, y, Ne, Nm, Te, Tm), and return SWGOLO's seven outputs: tanh(x0, y0, E, theta),
(sin phi, cos phi), sigmoid(gamma/hadron).

- ``fc``: SWGOLO's fully connected ``Reconstruction`` (swgolo.functions), unchanged.
- ``deepsets``: one small network applied to every unit, pooled over units, then a
  second small network. It does not depend on the order of the units and works for any
  number of them.
"""

from pathlib import Path

import torch
import torch.nn as nn

from swgolo.functions import Reconstruction

ARCHS = ("fc", "deepsets")


def _mlp(sizes):
    layers = []
    for a, b in zip(sizes[:-1], sizes[1:]):
        layers += [nn.Linear(a, b), nn.ReLU()]
    return nn.Sequential(*layers[:-1])  # no activation after the last layer


class DeepSetsReconstruction(nn.Module):
    """phi (per unit) -> mean and max over units -> rho -> SWGOLO's output heads.

    Each unit's features are first put on comparable scales with fixed (not learned)
    transformations: positions in km, log(1 + count) for the particle counts, arrival
    times in microseconds (they span about +-2.7 us).
    """

    n_features = 6

    def __init__(self, hidden=128, output_dim=7):
        super().__init__()
        self.phi = _mlp([self.n_features, hidden, hidden, hidden])
        self.rho = _mlp([2 * hidden, hidden, 64, output_dim])

    @staticmethod
    def scale(units):
        x, y, ne, nm, te, tm = units.unbind(-1)
        return torch.stack((x / 1000, y / 1000,
                            torch.log1p(ne.clamp(min=0)), torch.log1p(nm.clamp(min=0)),
                            te / 1000, tm / 1000), dim=-1)

    def forward(self, x):
        units = x.view(x.shape[0], -1, self.n_features)        # (B, N, 6)
        h = torch.relu(self.phi(self.scale(units)))            # (B, N, hidden)
        pooled = torch.cat((h.mean(dim=1), h.amax(dim=1)), dim=1)
        out = self.rho(pooled)
        return torch.cat([torch.tanh(out[:, 0:4]), out[:, 4:6], torch.sigmoid(out[:, 6:7])], dim=1)


def build_model(arch="fc"):
    if arch == "fc":
        return Reconstruction()
    if arch == "deepsets":
        return DeepSetsReconstruction()
    raise ValueError(f"unknown architecture {arch!r}; expected one of {ARCHS}")


def arch_of(state_dict):
    """Architecture name of a saved state dict, from its parameter names."""
    if any(k.startswith("phi.") for k in state_dict):
        return "deepsets"
    if "L1.weight" in state_dict:
        return "fc"
    raise ValueError("unrecognized network weights")


def load_model(path, eval_mode=True):
    """Load a model saved by training.py (state dict) or optimization.py (checkpoint)."""
    state = torch.load(Path(path), map_location="cpu")
    state = state.get("model_state_dict", state)
    model = build_model(arch_of(state))
    model.load_state_dict(state)
    if eval_mode:
        model.eval()
    return model


def n_parameters(model):
    return sum(p.numel() for p in model.parameters())
