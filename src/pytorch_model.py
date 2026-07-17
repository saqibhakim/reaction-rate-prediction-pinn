import torch.nn as nn


class MultiTaskReactorPINN(nn.Module):
    """
    Multi-output neural network predicting
    CSTR and PFR conversions.
    """

    def __init__(self):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(2, 64),
            nn.Tanh(),

            nn.Linear(64, 64),
            nn.Tanh(),

            nn.Linear(64, 2),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.net(x)