import torch
import torch.nn as nn

from preprocessing import (
    T_MIN,
    T_MAX,
    TAU_MIN,
    TAU_MAX,
)

# Physical constants
R = 8.314          # J/mol/K
A = 1e7            # 1/s
EA = 80000.0       # J/mol


def pinn_loss(model, X, Y_cstr_true, Y_pfr_true):
    """
    Compute the combined data loss and physics-informed loss.
    """

    mse = nn.MSELoss()

    # --------------------------
    # Model predictions
    # --------------------------
    pred_cstr, pred_pfr = torch.chunk(model(X), 2, dim=1)

    # --------------------------
    # Data loss
    # --------------------------
    data_loss = (
        mse(pred_cstr, Y_cstr_true)
        + mse(pred_pfr, Y_pfr_true)
    )

    # --------------------------
    # Recover physical variables
    # --------------------------
    T_scaled, tau_scaled = torch.chunk(X, 2, dim=1)

    T_phys = T_scaled * (T_MAX - T_MIN) + T_MIN
    tau_phys = tau_scaled * (TAU_MAX - TAU_MIN) + TAU_MIN

    # --------------------------
    # Arrhenius kinetics
    # --------------------------
    k = A * torch.exp(-EA / (R * T_phys))

    expected_cstr = (k * tau_phys) / (1 + k * tau_phys)
    expected_pfr = 1 - torch.exp(-k * tau_phys)

    # --------------------------
    # Physics loss
    # --------------------------
    physics_loss = (
        mse(pred_cstr, expected_cstr)
        + mse(pred_pfr, expected_pfr)
    )

    total_loss = data_loss + 0.5 * physics_loss

    return total_loss