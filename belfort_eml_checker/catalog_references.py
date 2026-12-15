"""Untrained, local compatibility fixtures; not pretrained task models."""

import hashlib
from pathlib import Path

from torch import nn


class TabularMLP(nn.Module):
    """Twelve numeric features to a single score, with a square activation."""

    def __init__(self):
        super().__init__()
        self.hidden = nn.Linear(12, 16)
        self.score = nn.Linear(16, 1)

    def forward(self, features):
        x = self.hidden(features)
        return self.score(x * x)


class SensorCNN1d(nn.Module):
    """Three sensor channels, 32 samples; no claim of trained accuracy."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv1d(3, 8, kernel_size=3)
        self.pool = nn.AvgPool1d(2)
        self.flatten = nn.Flatten()
        self.score = nn.Linear(8 * 15, 2)

    def forward(self, samples):
        x = self.conv(samples)
        return self.score(self.flatten(self.pool(x * x)))


def reference_model(name):
    model, shape = {"tabular_mlp": (TabularMLP, [12]),
                    "sensor_cnn1d": (SensorCNN1d, [3, 32])}[name]
    revision = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    return model(), shape, "Local reference sha256:" + revision
