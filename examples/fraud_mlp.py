"""A small, untrained tabular model for fraud-scoring compatibility checks."""

import torch
from torch import nn


class FraudMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden = nn.Linear(12, 16)
        self.score = nn.Linear(16, 1)

    def forward(self, features):
        x = self.hidden(features)
        return self.score(x * x)


model = FraudMLP().eval()
example_input = torch.zeros(1, 12)
