from swgolo import config
config.start_log("inputs_labels")  # stdout -> log dir, stderr (errors, tracebacks) -> err dir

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

out_dir = config.DATA_DIR
out_dir.mkdir(parents=True, exist_ok=True)

t0 = time.time()
x, y = Layouts()
x = torch.tensor(x, dtype = torch.float32)
y = torch.tensor(y, dtype = torch.float32)


# TEST DATA GENERATION. Number of showers in the test set defined in the functions.py

inputs = torch.zeros((Nevents, Nunits, 6))
labels = torch.zeros((Nevents, 7))

for i in range(Nevents):
    Ne, Nm, Te, Tm, x0, y0, E, theta, phi, shower_type = GenerateShowers(x, y)

    #Normalize the Labels:
    E_norm, theta_norm, sin, cos = NormalizeLabels(E, theta, phi)
    x0 = x0 / 5000 #[km]
    y0 = y0 / 5000 #[km]
    shower_value = shower_converter(shower_type)

    input_vector = np.column_stack((x, y, Ne, Nm, Te, Tm))

    inputs[i] = torch.tensor(input_vector, dtype = torch.float32)
    labels[i] = torch.tensor([x0, y0, E_norm, theta_norm, sin, cos, shower_value], dtype = torch.float32)

    if (i + 1) % max(1, Nevents // 100) == 0:
        print(f"Shower generation is {int(100 * (i + 1) / Nevents)}% done")

torch.save(inputs, out_dir / "inputs.pt")
torch.save(labels, out_dir / "labels.pt")



# VALIDATION SET DATA GENERATION Number of events in the validation set = 20k, i.e 10% of the training set #

inputs_val = torch.zeros((Nvalidation, Nunits, 6))
labels_val = torch.zeros((Nvalidation, 7))

for i in range(Nvalidation):
    Ne, Nm, Te, Tm, x0, y0, E, theta, phi, shower_type = GenerateShowers(x, y)

    #Normalize the Labels:
    E_norm, theta_norm, sin, cos = NormalizeLabels(E, theta, phi)
    x0 = x0 / 5000 #[km]
    y0 = y0 / 5000 #[km]
    shower_value = shower_converter(shower_type)

    input_vector = np.column_stack((x, y, Ne, Nm, Te, Tm))

    inputs_val[i] = torch.tensor(input_vector, dtype = torch.float32)
    labels_val[i] = torch.tensor([x0, y0, E_norm, theta_norm, sin, cos, shower_value], dtype = torch.float32)

    if (i + 1) % max(1, Nvalidation // 10) == 0:
        print(f"Validation generation is {int(100 * (i + 1) / Nvalidation)}% done")

torch.save(inputs_val, out_dir / "inputs_val.pt")
torch.save(labels_val, out_dir / "labels_val.pt")
print("--- %s seconds ---" % (time.time() - t0))
print(f"training and validation sets saved to {out_dir}")
