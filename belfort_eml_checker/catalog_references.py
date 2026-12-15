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


class TabularResidualMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.project = nn.Linear(32, 32)
        self.mix = nn.Linear(32, 32)
        self.score = nn.Linear(32, 1)

    def forward(self, features):
        x = self.project(features)
        return self.score(x + self.mix(x.square()))


class TextEmbeddingPool(nn.Module):
    def __init__(self):
        super().__init__()
        self.project = nn.Linear(32, 16)

    def forward(self, embeddings):
        return self.project(embeddings.mean(dim=1))


class AudioWaveformCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv1d(1, 8, kernel_size=8, stride=4)
        self.pool = nn.AvgPool1d(8)
        self.score = nn.Linear(8, 4)

    def forward(self, waveform):
        x = self.conv(waveform)
        return self.score(self.pool(x.square()).mean(dim=2))


REFERENCE_MODELS = {
    "tabular_mlp": (TabularMLP, [12], "tabular"),
    "sensor_cnn1d": (SensorCNN1d, [3, 32], "time-series"),
    "tabular_residual_mlp": (TabularResidualMLP, [32], "tabular"),
    "text_embedding_pool": (TextEmbeddingPool, [16, 32], "sentence-similarity"),
    "audio_waveform_cnn": (AudioWaveformCNN, [1, 1024], "audio-classification"),
}


def reference_model(name):
    model, shape, _ = REFERENCE_MODELS[name]
    revision = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    return model(), shape, "Local reference sha256:" + revision
