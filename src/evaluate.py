"""
Model evaluation and extrapolation analysis.
"""

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from joblib import load
from pinn import (
    MultiTaskReactorPINN,
    R,
    A,
    Ea,
    T_min,
    T_max,
    tau_min,
    tau_max,
)

# --------------------------------------------------
# Load trained model
# --------------------------------------------------

model = MultiTaskReactorPINN()
model.load_state_dict(torch.load("../models/pinn_model.pth"))
model.eval()

# --------------------------------------------------
# Generate extrapolation test data
# --------------------------------------------------

T_extrap = np.linspace(800, 1500, 100).reshape(-1, 1)
tau_fixed = np.full_like(T_extrap, 50.0)
C0_fixed = np.full_like(T_extrap, 1.0)

T_scaled = (T_extrap - T_min) / (T_max - T_min)
tau_scaled = (tau_fixed - tau_min) / (tau_max - tau_min)

X_test = torch.FloatTensor(
    np.hstack((T_scaled, tau_scaled))
)

# --------------------------------------------------
# PINN Predictions
# --------------------------------------------------

with torch.no_grad():
    preds = model(X_test).numpy()

pinn_cstr = preds[:, 0]
pinn_pfr = preds[:, 1]

# --------------------------------------------------
# Analytical Solution
# --------------------------------------------------

k = A * np.exp(-Ea / (R * T_extrap))

true_cstr = (k * tau_fixed) / (1 + k * tau_fixed)
true_pfr = 1 - np.exp(-k * tau_fixed)

# --------------------------------------------------
# Optional Random Forest Comparison
# --------------------------------------------------

plot_rf = False

try:
    

    rf_model = load("../models/random_forest_cstr.pkl")

    df = pd.DataFrame({
        "Temperature_K": T_extrap.flatten(),
        "Residence_time_s": tau_fixed.flatten(),
        "Initial_Concentration": C0_fixed.flatten()
    })

    rf_pred = rf_model.predict(df)
    plot_rf = True

except:
    pass

# --------------------------------------------------
# Plot
# --------------------------------------------------

plt.figure(figsize=(10,6))

plt.plot(
    T_extrap,
    true_cstr,
    "--",
    label="Analytical Physics"
)

plt.plot(
    T_extrap,
    pinn_cstr,
    label="PINN"
)

if plot_rf:
    plt.plot(
        T_extrap,
        rf_pred,
        "-.",
        label="Random Forest"
    )

plt.axvline(
    873,
    linestyle=":",
    label="Training Limit"
)

plt.xlabel("Temperature (K)")
plt.ylabel("Conversion")
plt.title("PINN Extrapolation Performance")

plt.grid(True)
plt.legend()

plt.savefig("../figures/extrapolation.png", dpi=300)
plt.show()