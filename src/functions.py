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
from pathlib import Path
from matplotlib import colors
from matplotlib.colors import LogNorm
from matplotlib.colors import Normalize
from torch.utils.data import TensorDataset, DataLoader

# Paths and run sizes come from config.ini (see config.py).
import config
from swgo_surrogate import SWGOShowerSurrogate, THETA_MAX, ENERGY_MIN, ENERGY_MAX
from core_region import sample_union_disks


# GLOBAL VARIABLES USED IN FUNCTIONS

#Constants
theta_max = THETA_MAX  # 65 deg: zenith range of the shower surrogate (swgo_surrogate.py)
E_min, E_max = ENERGY_MIN, ENERGY_MAX  # PeV

#Detector units: one tank of radius unit_radius_m (config.ini; 1.91 m is SWGO's A1 tank)
TankRadius = config.UNIT_RADIUS_M
TankArea = np.pi * TankRadius ** 2
sigma_time = 10. #Time resolution of one signal particle [ns]
IntegrationWindow = 128. #Accidental-background window [ns]
Rslack = 2000. #Shower cores are drawn within this distance [m] of some unit

#Sizes
Nunits = 90

#NN
Nevents = config.N_EVENTS
Nvalidation = config.N_VALIDATION


# SHOWER GENERATOR
'''
Showers come from SWGOShowerSurrogate (swgo_surrogate.py, by Federico Nardi; a PyTorch
translation of swgolo199SA.cpp): expected electromagnetic and muon counts and arrival
times per unit, sampled with Poisson counts and the C++ timing model. Shower cores are
drawn uniformly over the union of Rslack disks around the units (core_region.py).
'''
_surrogate = None


def surrogate():
    """The shared SWGOShowerSurrogate, built on first use from the fit tables in config.ini."""
    global _surrogate
    if _surrogate is None:
        _surrogate = SWGOShowerSurrogate(config.PHOTON_FIT, config.PROTON_FIT,
                                         integration_window_ns = IntegrationWindow)
    return _surrogate


def Layouts():
    R = [50, 200, 350, 550, 750, 1000]
    x = []
    y = []

    for i, r in enumerate(R):
        if i == 0:
            for j in range(3):
                x.append(r * np.cos(j *np.pi * 2 / 3))
                y.append(r * np.sin(j *np.pi * 2 / 3))

        if i == 1:
            for j in range(9):
                x.append(r * np.cos(j * np.pi * 2 / 9))
                y.append(r * np.sin(j * np.pi * 2 / 9))

        if i == 2:
            for j in range(12):
                x.append(r * np.cos(j * np.pi * 2 / 12))
                y.append(r * np.sin(j * np.pi * 2 / 12))

        if i == 3:
            for j in range(15):
                x.append(r * np.cos(j * np.pi * 2 / 15))
                y.append(r * np.sin(j * np.pi * 2 / 15))

        if i == 4:
            for j in range(18):
                x.append(r * np.cos(j * np.pi * 2 / 18))
                y.append(r * np.sin(j * np.pi * 2 / 18))

        if i == 5:
            for j in range(33):
                x.append(r * np.cos(j * np.pi * 2 / 33))
                y.append(r * np.sin(j * np.pi * 2 / 33))

    return x, y


def simulate_showers(x, y, n, mode = "train", rng = None, differentiable = False):
    """Simulate n showers on the layout (x, y) [m] with the shower surrogate.

    mode "train": half gammas, half protons; energy log-uniform in [0.1, 10] PeV.
    mode "opt":   the optimizer's mix: an E^-2.7 spectrum, gamma and proton 1:1 (SWGOLO's
                  hg_dist, 1e-4 gammas, was never applied upstream; the 1:1 mix is kept).
    Both: zenith uniform in cos(theta) over [0, 65 deg], azimuth uniform in (-pi, pi],
    cores uniform over the union of Rslack disks around the units.

    rng: numpy Generator for every draw (default: one seeded from np.random, so
    np.random.seed makes runs repeatable). Counts are Poisson. With differentiable=True
    the counts and times keep their sampled values but carry the gradient of their
    expectations with respect to x and y (straight-through estimator).

    Returns Ne, Nm, Te, Tm of shape (n, Nunits) (float32; time 0 where a unit saw
    nothing), x0, y0, E, theta, phi of shape (n,), primary of shape (n,) with 1 for a
    proton and 0 for a gamma (as shower_converter), and the area [m^2] the cores were
    drawn over.
    """
    if rng is None:
        rng = np.random.default_rng(np.random.randint(2**31))
    model = surrogate()
    x = torch.as_tensor(x, dtype = torch.float32)
    y = torch.as_tensor(y, dtype = torch.float32)
    xy = torch.stack((x, y), dim = 1).to(torch.float64)
    if not differentiable:
        xy = xy.detach()

    proton = rng.random(n) >= .5
    if mode == "train":
        u = rng.random(n)
        energy = E_min * (E_max / E_min) ** u
    elif mode == "opt":
        exponent = 1. - 2.7
        u = rng.random(n)
        energy = (E_min ** exponent + u * (E_max ** exponent - E_min ** exponent)) ** (1. / exponent)
    else:
        raise ValueError("mode must be 'train' or 'opt'")
    theta = np.arccos(1. - rng.random(n) * (1. - np.cos(theta_max)))
    phi = rng.uniform(-np.pi, np.pi, n)
    cores, weights, _ = sample_union_disks(xy.detach().numpy(), n, radius_m = Rslack, rng = rng)
    area = float(weights.mean())
    gen = torch.Generator().manual_seed(int(rng.integers(2**63)))

    Ne = torch.zeros((n, Nunits), dtype = torch.float32)
    Nm, Te, Tm = Ne.clone(), Ne.clone(), Ne.clone()
    for is_proton, primary in ((False, "gamma"), (True, "proton")):
        idx = np.flatnonzero(proton == is_proton)
        if len(idx) == 0:
            continue
        rates = model.rates(xy, energy[idx], theta[idx], phi[idx], cores[idx], primary,
                            area_m2 = TankArea)
        obs = model.sample_observations(rates, sigma_time_ns = sigma_time, generator = gen)
        for out, count, time_key, rate_key in ((Ne, "electromagnetic", "t_e_ns", "electromagnetic"),
                                               (Nm, "muon", "t_mu_ns", "muon")):
            N = obs[count].to(torch.float64)
            T = torch.nan_to_num(obs[time_key], nan = 0.)
            if differentiable:
                seen = (N > 0).to(torch.float64)
                N = rates[rate_key] + (N - rates[rate_key]).detach()
                T = seen * (rates["t_expected_ns"] + (T - rates["t_expected_ns"]).detach())
            rows = torch.as_tensor(idx)
            if out is Ne:
                Ne = Ne.index_copy(0, rows, N.float()); Te = Te.index_copy(0, rows, T.float())
            else:
                Nm = Nm.index_copy(0, rows, N.float()); Tm = Tm.index_copy(0, rows, T.float())

    as_t = lambda a: torch.as_tensor(a, dtype = torch.float32)
    return (Ne, Nm, Te, Tm, as_t(cores[:, 0]), as_t(cores[:, 1]), as_t(energy), as_t(theta),
            as_t(phi), as_t(proton), area)


def powerlawdist(E_min = 0.1, E_max = 10, index = 2.7):
    # Inverse transform sampling
    r = np.random.rand()
    exponent = 1.0 - index
    Emin_pow = E_min**exponent
    Emax_pow = E_max**exponent
    energies = (Emin_pow + r * (Emax_pow - Emin_pow)) ** (1.0 / exponent)

    return energies

def hg_dist():
    r = np.random.rand()

    if r <= 1e-4:
        shower = "g"
    else:
        shower = "h"

    return shower


def symmetry_loss(x, y, n_symmetry = 3, center = (0.0, 0.0)):
    #Penalizes deviation from n-fold rotational symmetry without relying on grouping.
    #Matches each rotated point to its nearest neighbor in the original set.
    x_centered = x - center[0]
    y_centered = y - center[1]
    coords = torch.stack([x_centered, y_centered], dim=1)  # (N, 2)

    sym_loss = 0.0
    for i in range(1, n_symmetry):
        theta = 2 * np.pi * i / n_symmetry
        R = torch.tensor([
            [np.cos(theta), -np.sin(theta)],
            [np.sin(theta),  np.cos(theta)]
        ], dtype=coords.dtype, device=coords.device)

        rotated = coords @ R.T  # (N, 2)

        # Compute pairwise distances between rotated and original coords
        dists = torch.cdist(rotated, coords, p=2)  # (N, N)

        # Find nearest neighbor for each rotated point
        min_dists, _ = dists.min(dim=1)

        sym_loss += min_dists.mean()

    return sym_loss / (n_symmetry - 1)


def shower_converter(s):
    if s == "h":
        b = 1.0
    elif s == "g":
        b = .0
    else:
        warnings.warn("Shower type is not defined!")

    return b

def shower_identification(v):
    if v >= .5:
        t = "h"
    elif 0 <= v and v < .5:
        t = "g"
    else:
        warnings.warn("Shower type is not defined!")

    return t

print('all libraries were loaded')




##################
# NEURAL NETWORK #
##################
'''
In this section we are creating our neural network, we will train it with some simulated EAS. the idea is to feed the network with detector positions, with detected number of particles, and time of arrival. Then we neural network output will be energy of the shower, angles, and shower core (X, Y)

We have to determine the number of hidden layers and number of neurons by hand, as there is no optimization regarding these parameters.

We will keep learning rate small, ie. lr = 1e-5, otherwise NN tends to overfit

It might be argued that for the first part there is no reason to keep positions of the detectors as inputs in our network, but that part will be useful when we need to train our NN again for new positions.
'''
class Reconstruction(nn.Module):
    def __init__(self, input_features = 6, num_detectors = 90, hidden_lay1 = 512, hidden_lay2 = 256,
                 hidden_lay3 = 128, hidden_lay4 = 64, hidden_lay5 = 32, output_dim = 7):
        super(Reconstruction, self).__init__()
        self.num_detectors = num_detectors
        self.input_features = input_features

        #We have to flatten the input, since we are using fully connected neural network
        self.L1 = nn.Linear(num_detectors * input_features, hidden_lay1)
        self.L2 = nn.Linear(hidden_lay1, hidden_lay2)
        self.L3 = nn.Linear(hidden_lay2, hidden_lay3)
        self.L4 = nn.Linear(hidden_lay3, hidden_lay4)
        self.L5 = nn.Linear(hidden_lay4, hidden_lay5)
        self.L6 = nn.Linear(hidden_lay5, output_dim)
        self.tanh = nn.Tanh()
        self.relu = nn.ReLU()
        self.sig = nn.Sigmoid()
        self.dropout = nn.Dropout(0.1) #This way we drop a fraction of the neurons randomly at iteration,
        #So that our network won't rely on some specific network path

        #Output_dim = 6 means: we will have an output containing (X0, Y0, E0, Theta0, Phi0, Shower_type)

    def forward(self, x):
        out = self.L1(x)
        out = self.relu(out)
        out = self.dropout(out)
        out = self.L2(out)
        out = self.relu(out)
        out = self.L3(out)
        out = self.relu(out)
        out = self.L4(out)
        out = self.relu(out)
        out = self.L5(out)
        out = self.relu(out)
        out = self.L6(out)

        class_out = self.sig(out[:, 6:7])
        param_out = self.tanh(out[:, 0:4])
        phi_out = out[:, 4:6]

        return torch.cat([param_out, phi_out, class_out], dim = 1)

#These functions are needed to normalize the labels and denormalize the outputs, otherwise the scales change too much that
#NN training will fail
def NormalizeLabels(E, theta, phi):
    E_norm = 2 * (E - .1) / (10 - .1) - 1
    theta_norm = 2 * theta / (theta_max) - 1
    sin = torch.sin(phi)
    cos = torch.cos(phi)

    return E_norm, theta_norm, sin, cos

def DenormalizeLabels(E_norm, theta_norm, sin, cos):
    E = 0.1 + (E_norm + 1) * (10 - 0.1) / 2
    theta = (theta_norm + 1) * theta_max / 2
    phi = torch.atan2(sin, cos)

    return E, theta, phi


#We use this class in the case of early stop
#If our network stops improving after some time there is no need to continue

class EarlyStopping:
    def __init__(self, patience = 30, min_delta = 1e-5):
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss = float('inf')
        self.counter = 0
        self.early_stop = False

    def __call__(self, val_loss):
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True




##############################
# UTILITIES and OPTIMIZATION #
##############################
'''
These functions are defined to optimize the unit positions maximizing the value of utility functions
'''
def reconstructability(events):
    layout_threshold = 5. #We accept the arrays detecting >= 5 particles
    tau_layout = 5.
    reconstruct_threshold = 3.
    tau_reconstruct = 5.

    soft_detect = torch.sigmoid(tau_layout * (events - layout_threshold))
    n = torch.sum(soft_detect, dim = 1)

    r = torch.sigmoid(tau_reconstruct * (n - reconstruct_threshold))

    return r

#I will try to smooth the function and make it differentiable for PyTorch, the code is below, I am not 100% sure if this
#code translates exactly what I want to do, but we can check

def U_PR(r):
    u = torch.sqrt(torch.sum(r) + 1e-6) #1e-6 is for stability

    return u



def U_E(E_preds, E_trues, r):
    u = torch.sum(r / ((E_preds - E_trues) ** 2 + .01))

    return u



def U_TH(Th_preds, Th_trues, r):
    u = torch.sum(r / ((Th_preds - Th_trues) ** 2 + .00001))

    return u



def barycentric_coords(P, A, B, C):
    """
    Compute barycentric coordinates for each point P with respect to triangle ABC.
    P: Tensor of shape (N, 2)
    A, B, C: Tensors of shape (2,)
    """
    v0 = C - A
    v1 = B - A
    v2 = P - A

    d00 = v0 @ v0
    d01 = v0 @ v1
    d11 = v1 @ v1
    d20 = torch.sum(v2 * v0, dim=1)
    d21 = torch.sum(v2 * v1, dim=1)

    denom = d00 * d11 - d01 * d01 + 1e-8
    u = (d11 * d20 - d01 * d21) / denom
    v = (d00 * d21 - d01 * d20) / denom
    return u, v



def project_to_triangle(x, y):
    """
    Projects each (x[i], y[i]) point inside the triangle defined by:
    A = (-3200, 2000), B = (1800, 2000), C = (1800, -3600)
    x, y: tensors of shape (N,)
    Returns: projected x and y, tensors of shape (N,)
    """
    A = torch.tensor([-3800.0, 1500.0], device=x.device)
    B = torch.tensor([1200.0, 1500.0], device=x.device)
    C = torch.tensor([1200.0, -4100.0], device=x.device)

    P = torch.stack([x, y], dim=1)  # (N, 2)

    # Compute barycentric coordinates
    u, v = barycentric_coords(P, A, B, C)

    # Determine which points are inside the triangle
    inside = (u >= 0) & (v >= 0) & (u + v <= 1)

    # Clip to triangle: u, v ∈ [0, 1], u + v ≤ 1
    u_clipped = torch.clamp(u, 0.0, 1.0)
    v_clipped = torch.clamp(v, 0.0, 1.0)
    uv_sum = u_clipped + v_clipped
    over = uv_sum > 1.0
    u_clipped[over] = u_clipped[over] / uv_sum[over]
    v_clipped[over] = v_clipped[over] / uv_sum[over]

    v0 = C - A
    v1 = B - A
    P_proj = A + u_clipped.unsqueeze(1) * v0 + v_clipped.unsqueeze(1) * v1

    # If already inside, keep P. Otherwise, use projection.
    final_P = torch.where(inside.unsqueeze(1), P, P_proj)

    return final_P[:, 0], final_P[:, 1]  # x_proj, y_proj



class LearnableXY(torch.nn.Module):
    def __init__(self, x_init, y_init):
        super().__init__()
        self.x = torch.nn.Parameter(x_init)
        self.y = torch.nn.Parameter(y_init)

    def forward(self):
        return self.x, self.y




def push_apart(module, min_dist = 2 * TankRadius):
    x, y = module()  # Correctly calls forward()
    coords = torch.stack([x, y], dim=1)  # shape (N, 2)

    with torch.no_grad():
        for i in range(coords.shape[0]):
            diffs = coords[i] - coords
            dists = torch.norm(diffs, dim=1)
            mask = (dists < min_dist) & (dists > 0)

            for j in torch.where(mask)[0]:
                direction = diffs[j] / dists[j]
                displacement = 0.5 * (min_dist - dists[j]) * direction
                coords[i] += displacement
                coords[j] -= displacement

        # Update learnable parameters in-place
        module.x.data.copy_(coords[:, 0])
        module.y.data.copy_(coords[:, 1])
