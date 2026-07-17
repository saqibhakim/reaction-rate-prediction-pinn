# Physics-Informed Neural Network for Reaction Rate & Reactor Conversion Prediction

A machine learning project that combines **Chemical Reaction Engineering** and **Deep Learning** to predict reactor conversion using both **data-driven** and **physics-informed** approaches.

The project generates a synthetic dataset using first-order reaction kinetics and compares traditional machine learning models with a **Physics-Informed Neural Network (PINN)** implemented in **PyTorch**.

---

## Motivation

Machine learning models generally perform well within the range of training data but often fail when asked to extrapolate to unseen operating conditions.

In Chemical Engineering, however, governing equations are already known.

Instead of relying purely on data, this project incorporates **Arrhenius kinetics** and **reactor design equations** directly into the neural network loss function, allowing the model to remain physically consistent while learning from data.

---

## Objectives

- Generate a synthetic reaction engineering dataset
- Predict reactor conversion for:
  - Continuous Stirred Tank Reactor (CSTR)
  - Plug Flow Reactor (PFR)
- Compare:
  - Linear Regression
  - Random Forest Regressor
  - Physics-Informed Neural Network (PINN)
- Evaluate extrapolation beyond the training domain

---

## Engineering Background

A first-order irreversible reaction is assumed.

Reaction rate constant:

\[
k = A e^{-E_a/(RT)}
\]

where

- Temperature (K)
- Residence Time (s)
- Initial Concentration

are used to generate reactor conversions.

### CSTR Conversion

\[
X=\frac{k\tau}{1+k\tau}
\]

### PFR Conversion

\[
X=1-e^{-k\tau}
\]

These analytical equations are also used as physics constraints inside the PINN.

---

## Machine Learning Pipeline

```
Synthetic Dataset
        │
        ▼
Data Preprocessing
        │
        ▼
Classical Machine Learning
        │
        ├── Linear Regression
        └── Random Forest
        │
        ▼
Physics-Informed Neural Network
        │
        ▼
Performance Comparison
        │
        ▼
Extrapolation Analysis
```

---

## Repository Structure

```
reaction-rate-prediction-pinn/

├── data/
│   └── raw/
│       └── experiments.csv
│
├── figures/
│
├── models/
│
├── notebooks/
│   ├── classical_ml.ipynb
│   └── pinn.ipynb
│
├── results/
│
├── src/
│   ├── data_generation.py
│   ├── preprocessing.py
│   ├── classical_ml.py
│   ├── pytorch_model.py
│   ├── pinn.py
│   ├── train.py
│   ├── evaluate.py
│   └── utils.py
│
├── README.md
├── requirements.txt
└── LICENSE
```

---

## Features

- Synthetic dataset generation using Arrhenius kinetics
- Classical ML baseline models
- PyTorch implementation
- Multi-output neural network
- Physics-informed loss function
- Automatic differentiation
- Reactor physics constraints
- Extrapolation analysis
- Modular project structure

---

## Technologies Used

- Python
- PyTorch
- Scikit-Learn
- NumPy
- Pandas
- Matplotlib
- SciPy
- Jupyter Notebook

---

## Results

The project compares

- Linear Regression
- Random Forest
- Physics-Informed Neural Network

using RMSE and visual comparison.

The PINN additionally satisfies the governing reactor equations during optimization, resulting in physically consistent predictions even when evaluated beyond the training temperature range.

---

## Installation

Clone the repository

```bash
git clone https://github.com/saqibhakim/reaction-rate-prediction-pinn.git
```

Install dependencies

```bash
pip install -r requirements.txt
```

---

## Running the Project

Generate the dataset

```bash
python src/data_generation.py
```

Train the classical models

```bash
python src/classical_ml.py
```

Train the PINN

```bash
python src/train.py
```

Evaluate the trained models

```bash
python src/evaluate.py
```

---

## Future Improvements

- Train on experimental reactor datasets
- Support multiple reaction orders
- Extend to non-isothermal reactors
- Incorporate uncertainty quantification
- Deploy as an interactive Streamlit application

---

## Author

**Saqib Hakim**

B.Tech Chemical Engineering  
Minor in Mathematics & Computing  
National Institute of Technology Warangal

- LinkedIn: https://www.linkedin.com/in/saqib-hakim-629a98337
- GitHub: https://github.com/saqibhakim

---

## License

This project is released under the MIT License.