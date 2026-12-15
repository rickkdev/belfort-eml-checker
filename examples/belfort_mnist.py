"""Load Belfort's published MNIST MLP or LoLA (trusted upstream pickle)."""

import os
from pathlib import Path
import sys

import numpy as np
import torch

root = Path(os.environ.get("BELFORT_EXAMPLES", Path(__file__).resolve().parents[2] / "eml-examples"))
variant = os.environ.get("BELFORT_MNIST_VARIANT", "mlp")
if variant not in {"mlp", "lola"}:
    raise ValueError("BELFORT_MNIST_VARIANT must be mlp or lola")
directory = root / variant
if not (directory / f"{variant}.py").is_file():
    raise FileNotFoundError("Set BELFORT_EXAMPLES to a trusted checkout of Belfort's eml-examples v0.3.0.")
sys.path.insert(0, str(directory.resolve()))
try:
    model = torch.load(directory / f"{variant}.pth", map_location="cpu", weights_only=False).eval()
finally:
    sys.path.pop(0)
with np.load(directory / "test_data.npz") as data:
    calibration_inputs = [torch.from_numpy(x).float().unsqueeze(0) for x in data["X"][:64]]
example_input = calibration_inputs[0]
