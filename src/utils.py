import torch
import numpy as np


R = 8.314
A = 1e7
Ea = 80000.0

T_MIN = 298.0
T_MAX = 873.0

TAU_MIN = 1.0
TAU_MAX = 200.0


def unscale_inputs(X):
    """
    Converts normalized inputs back to physical units.
    """

    T_scaled = X[:, 0:1]
    tau_scaled = X[:, 1:2]

    T = T_scaled * (T_MAX - T_MIN) + T_MIN
    tau = tau_scaled * (TAU_MAX - TAU_MIN) + TAU_MIN

    return T, tau


def analytical_conversion(T, tau):
    """
    Analytical CSTR and PFR conversions using Arrhenius kinetics.
    """

    if isinstance(T, torch.Tensor):

        k = A * torch.exp(-Ea / (R * T))

        cstr = (k * tau) / (1 + k * tau)
        pfr = 1 - torch.exp(-k * tau)

    else:

        k = A * np.exp(-Ea / (R * T))

        cstr = (k * tau) / (1 + k * tau)
        pfr = 1 - np.exp(-k * tau)

    return cstr, pfr