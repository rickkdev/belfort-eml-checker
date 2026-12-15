"""Regression: timm emits inference dropout, which is an identity, not unknown."""

import pytest
import torch

from belfort_eml_checker import check_model


@pytest.mark.parametrize("probability", [0.0, 0.5, 1.0])
def test_inference_dropout_is_exact_identity(probability):
    class InferenceDropout(torch.nn.Module):
        def forward(self, x):
            return torch.nn.functional.dropout(x, p=probability, training=False)

    model = InferenceDropout().eval()
    sample = torch.randn(2, 3)
    assert torch.equal(model(sample), sample)
    report = check_model(model, sample)
    assert report.verdict == "supported"
    assert all(op.status == "supported" for op in report.operations)


def test_explicit_training_dropout_stays_unknown():
    class TrainingDropout(torch.nn.Module):
        def forward(self, x):
            return torch.nn.functional.dropout(x, p=0.5, training=True)

    # Eval mode does not override a functional call's explicit training flag.
    assert check_model(TrainingDropout().eval(), torch.ones(2, 3)).verdict == "unknown"
