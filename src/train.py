import torch

from preprocessing import load_dataset
from pytorch_model import MultiTaskReactorPINN
from pinn import pinn_loss


def train():

    # Load data
    X_data, Y_cstr, Y_pfr = load_dataset("../data/raw/experiments.csv")

    # Model
    model = MultiTaskReactorPINN()

    # Optimizer
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.005
    )

    # Training subset (used in notebook)
    # Use a subset during experimentation for faster training.
    # Remove slicing to train on the full dataset.
    X_train = X_data[:2000]
    Y_cstr_train = Y_cstr[:2000]
    Y_pfr_train = Y_pfr[:2000]

    epochs = 1500

    print("Training Physics-Informed Neural Network...")

    for epoch in range(epochs + 1):

        optimizer.zero_grad()

        loss = pinn_loss(
            model,
            X_train,
            Y_cstr_train,
            Y_pfr_train
        )

        loss.backward()
        optimizer.step()

        if epoch % 300 == 0:
            print(f"Epoch {epoch:04d} | Loss: {loss.item():.6f}")

    torch.save(
        model.state_dict(),
        "../models/pinn_model.pth"
    )

    print("Training complete.")
    print("Model saved to models/pinn_model.pth")


if __name__ == "__main__":
    train()