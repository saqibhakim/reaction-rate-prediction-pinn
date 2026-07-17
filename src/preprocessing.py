"""Data loading and preprocessing utilities."""

import numpy as np
import pandas as pd
import torch


# Scaling limits used throughout the project
T_MIN, T_MAX = 298.0, 873.0
TAU_MIN, TAU_MAX = 1.0, 200.0


def load_data(filepath: str):
    """
    Load the reactor dataset and return scaled PyTorch tensors.

    Parameters
    ----------
    filepath : str
        Path to experiments.csv

    Returns
    -------
    X_data : torch.FloatTensor
        Input features (Temperature, Residence Time)

    Y_cstr : torch.FloatTensor
        CSTR conversion targets

    Y_pfr : torch.FloatTensor
        PFR conversion targets
    """

    data = pd.read_csv(filepath)

    T_raw = data["Temperature_K"].values.reshape(-1, 1)
    tau_raw = data["Residence_time_s"].values.reshape(-1, 1)

    y_cstr = data["Conversion_CSTR"].values.reshape(-1, 1)
    y_pfr = data["Conversion_PFR"].values.reshape(-1, 1)

    # Feature scaling
    T_scaled = (T_raw - T_MIN) / (T_MAX - T_MIN)
    tau_scaled = (tau_raw - TAU_MIN) / (TAU_MAX - TAU_MIN)

    X_data = torch.FloatTensor(np.hstack((T_scaled, tau_scaled)))
    Y_cstr = torch.FloatTensor(y_cstr)
    Y_pfr = torch.FloatTensor(y_pfr)

    return X_data, Y_cstr, Y_pfr