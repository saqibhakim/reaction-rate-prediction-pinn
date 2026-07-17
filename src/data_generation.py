import pandas as pd
import numpy as np
import torch


T_MIN = 298.0
T_MAX = 873.0

TAU_MIN = 1.0
TAU_MAX = 200.0


def load_dataset(path="data/raw/experiments.csv"):
    """
    Loads reactor dataset and returns scaled tensors.
    """

    data = pd.read_csv(path)

    T = data["Temperature_K"].values.reshape(-1, 1)
    tau = data["Residence_time_s"].values.reshape(-1, 1)

    y_cstr = data["Conversion_CSTR"].values.reshape(-1, 1)
    y_pfr = data["Conversion_PFR"].values.reshape(-1, 1)

    T_scaled = (T - T_MIN) / (T_MAX - T_MIN)
    tau_scaled = (tau - TAU_MIN) / (TAU_MAX - TAU_MIN)

    X = torch.FloatTensor(np.hstack((T_scaled, tau_scaled)))

    Y_cstr = torch.FloatTensor(y_cstr)
    Y_pfr = torch.FloatTensor(y_pfr)

    return X, Y_cstr, Y_pfr
load_dataset()