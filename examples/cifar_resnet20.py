"""Standard CIFAR ResNet-20, NOT Belfort's own model; untrained weights."""

import torch
from torch import nn


class BasicBlock(nn.Module):
    def __init__(self, in_channels, channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, channels, 3, stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.relu = nn.ReLU()
        self.shortcut = nn.Identity()
        if stride != 1 or in_channels != channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, channels, 1, stride, bias=False),
                nn.BatchNorm2d(channels),
            )

    def forward(self, x):
        residual = self.relu(self.bn1(self.conv1(x)))
        residual = self.bn2(self.conv2(residual))
        return self.relu(residual + self.shortcut(x))


class StandardCifarResNet20(nn.Module):
    """He et al. (2016) CIFAR architecture, with option-B projection shortcuts."""

    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(),
        )
        self.stage1 = nn.Sequential(*(BasicBlock(16, 16) for _ in range(3)))
        self.stage2 = self._downsample_stage(16, 32)
        self.stage3 = self._downsample_stage(32, 64)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(64, 10)

    @staticmethod
    def _downsample_stage(in_channels, channels):
        return nn.Sequential(
            BasicBlock(in_channels, channels, stride=2),
            BasicBlock(channels, channels),
            BasicBlock(channels, channels),
        )

    def forward(self, x):
        x = self.stage3(self.stage2(self.stage1(self.stem(x))))
        return self.classifier(self.pool(x).flatten(1))


model = StandardCifarResNet20().eval()
example_input = torch.zeros(1, 3, 32, 32)
