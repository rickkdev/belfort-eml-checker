"""Stock torchvision ResNet-18 with random weights (no download)."""

import torch
from torchvision.models import resnet18

model = resnet18(weights=None).eval()
example_input = torch.zeros(1, 3, 224, 224)
