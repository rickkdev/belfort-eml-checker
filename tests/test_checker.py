from contextlib import redirect_stdout
import io
import json
import operator
from pathlib import Path
import runpy

import pytest
import torch
from torch import nn

from belfort_eml_checker import check_model
from belfort_eml_checker.cli import main


ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"


@pytest.fixture(scope="session", autouse=True)
def one_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def belfort():
    return pytest.importorskip("belfort_ml")


def test_fraud_mlp_and_exported_program():
    scope = runpy.run_path(str(EXAMPLES / "fraud_mlp.py"))
    model, sample = scope["model"], scope["example_input"]
    report = check_model(model, sample)
    assert report.verdict == "supported"
    assert [(op.layer, op.status) for op in report.operations] == [
        ("hidden", "supported"), ("<root>", "supported"), ("score", "supported"),
    ]
    assert report.depth is None and "Not computable" in report.depth_reason
    exported = check_model(torch.export.export(model, (sample,)), local_compile=True)
    assert exported.operations == report.operations
    assert exported.local_compile.status == "unavailable"


@pytest.mark.parametrize(("layers", "expected_depth", "risk"), [
    (1, 3, "low"), (2, 6, "medium"), (3, 9, "high"),
])
def test_fhe_cost_tracks_the_longest_branch(layers, expected_depth, risk):
    class Branches(nn.Module):
        def forward(self, x):
            left = right = x
            for _ in range(layers):
                left = torch.relu(left * 2)
                right = torch.sigmoid(right * 3)
            return left + right

    report = check_model(Branches().eval(), torch.ones(1, 3))
    assert report.to_dict()["fhe_cost"] == {
        "approximation_ops": 2 * layers, "sequential_depth": expected_depth,
        "bootstrap_risk": risk, "low_depth_limit": 4, "medium_depth_limit": 8,
    }


def test_fhe_cost_counts_linear_matmul_and_convolution_but_not_plaintext():
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(4, 4)
            self.conv = nn.Conv1d(1, 1, 1)

        def forward(self, x):
            weights = torch.sigmoid(self.linear.weight * 2)
            return self.linear(self.conv(x) @ weights)

    estimate = check_model(Model().eval(), torch.ones(1, 1, 4)).fhe_cost
    assert (estimate.approximation_ops, estimate.sequential_depth, estimate.bootstrap_risk) == (0, 3, "low")


def test_symbolic_export_does_not_count_unknown_approximations():
    model = nn.ReLU().eval()
    sample = torch.ones(2, 4)
    program = torch.export.export(model, (sample,), dynamic_shapes=({0: torch.export.Dim("batch")},))

    report = check_model(program)
    assert report.verdict == "unknown"
    assert report.fhe_cost.approximation_ops == 0
    assert report.fhe_cost.sequential_depth == 0


@pytest.mark.parametrize("operation", [operator.mul, torch.pow, operator.truediv])
def test_symbolic_export_counts_equivalent_multiplications(operation):
    class Model(nn.Module):
        def forward(self, x):
            return operation(x, x if operation is operator.mul else 2)

    sample = torch.ones(2, 4)
    program = torch.export.export(Model().eval(), (sample,), dynamic_shapes=({0: torch.export.Dim("batch")},))

    report = check_model(program)
    assert report.verdict == "unknown"
    assert report.fhe_cost.sequential_depth == 1


@pytest.mark.parametrize("variant", ["mlp", "lola"])
def test_belfort_mnist_examples(variant, belfort, monkeypatch):
    monkeypatch.setenv("BELFORT_MNIST_VARIANT", variant)
    try:
        scope = runpy.run_path(str(EXAMPLES / "belfort_mnist.py"))
    except FileNotFoundError as exc:
        pytest.skip(str(exc))
    report = check_model(scope["model"], scope["example_input"], local_compile=True,
                         calibration_inputs=scope["calibration_inputs"])
    assert report.verdict == "supported"
    assert report.local_compile.status == "accepted"
    assert report.local_compile.mismatches == ()
    assert {"act1", "act2"} <= {op.layer for op in report.operations}


def test_stock_resnet18(belfort):
    resnet18 = pytest.importorskip("torchvision.models").resnet18
    model = resnet18(weights=None).eval()
    report = check_model(model, torch.zeros(1, 3, 224, 224), local_compile=True)
    assert report.verdict == "unsupported"
    assert {op.layer for op in report.operations if op.status == "unsupported"} == {"maxpool"}
    assert sum(op.status == "needs-approximation" for op in report.operations) == 17
    assert not any(op.status == "unknown" for op in report.operations)
    assert report.local_compile.status == "rejected"
    assert "linalg.pooling_nchw_max" in report.local_compile.detail
    assert not report.local_compile.mismatches


def test_standard_cifar_resnet20_not_belforts_model(belfort):
    scope = runpy.run_path(str(EXAMPLES / "cifar_resnet20.py"))
    report = check_model(scope["model"], scope["example_input"], local_compile=True)
    assert report.verdict == "needs-approximation"
    approximations = [op for op in report.operations if op.status == "needs-approximation"]
    assert len(approximations) == 19
    assert {op.op for op in approximations} == {"aten.relu.default"}
    assert not any(op.status in {"unknown", "unsupported"} for op in report.operations)
    assert report.local_compile.status == "accepted"
    assert not report.local_compile.mismatches


class Chain(nn.Module):
    def forward(self, x):
        return x.mean((2, 3)).softmax(1)


def test_fixes_and_singleton_reduction():
    model = Chain().eval()
    report = check_model(model, torch.zeros(1, 3, 4, 4))
    mean, softmax = report.operations
    assert mean.status == softmax.status == "unsupported"
    assert "AdaptiveAvgPool2d" in mean.fix
    assert "after decryption" in softmax.fix
    assert all(op.source and op.accuracy for op in (mean, softmax))
    assert check_model(model, torch.zeros(1, 3, 1, 4)).operations[0].status == "supported"


def test_scalar_reduction_with_explicit_dim(belfort):
    class ScalarSum(nn.Module):
        def forward(self, x):
            return x.sum(dim=0)

    report = check_model(ScalarSum().eval(), torch.tensor(2.), local_compile=True)
    assert report.verdict == "supported"
    assert report.local_compile.status == "accepted"


def test_plaintext_only_max_pool(belfort):
    from typing import Annotated

    class Mixed(nn.Module):
        def forward(self, secret: Annotated[torch.Tensor, belfort.Secret], clear):
            return secret + torch.nn.functional.max_pool1d(clear, 2)

    report = check_model(Mixed().eval(), (torch.zeros(1, 2, 4), torch.zeros(1, 2, 8)),
                         local_compile=True)
    pool, add = report.operations
    assert pool.status == "supported" and not pool.encrypted
    assert add.encrypted and report.local_compile.status == "accepted"


def test_secret_annotation_matches_export_renamed_input(belfort):
    from typing import Annotated

    class Mixed(nn.Module):
        def forward(self, X: Annotated[torch.Tensor, belfort.Secret], clear):
            return (torch.nn.functional.max_pool2d(X, 2)
                    + torch.nn.functional.max_pool2d(clear, 2))

    sample = (torch.zeros(1, 1, 8, 8), torch.zeros(1, 1, 8, 8))
    report = check_model(Mixed().eval(), sample)
    secret_pool, clear_pool, add = report.operations
    assert secret_pool.encrypted and secret_pool.status == "unsupported"
    assert not clear_pool.encrypted and clear_pool.status == "supported"
    assert add.encrypted


def test_secret_annotation_with_multiple_variadic_inputs(belfort):
    from typing import Annotated

    class Mixed(nn.Module):
        def forward(self, secret: Annotated[torch.Tensor, belfort.Secret], *clear):
            return secret + torch.nn.functional.max_pool1d(clear[0] + clear[1], 2)

    sample = (torch.zeros(1, 2, 4), torch.zeros(1, 2, 8), torch.zeros(1, 2, 8))
    report = check_model(Mixed().eval(), sample, local_compile=True)
    _, pool, add = report.operations
    assert not pool.encrypted and pool.status == "supported"
    assert add.encrypted
    assert report.local_compile.status == "accepted"
    assert not report.local_compile.mismatches


def test_variadic_secret_annotation_does_not_make_other_inputs_plaintext(belfort):
    from typing import Annotated

    class Mixed(nn.Module):
        def forward(self, clear, *args: Annotated[torch.Tensor, belfort.Secret]):
            return torch.nn.functional.max_pool1d(clear, 2) + args[0] + args[1]

    sample = (torch.zeros(1, 2, 8), torch.zeros(1, 2, 4), torch.zeros(1, 2, 4))
    report = check_model(Mixed().eval(), sample, local_compile=True)
    pool = report.operations[0]
    assert pool.encrypted and pool.status == "unsupported"
    assert report.local_compile.status == "error"
    assert "'args' is not a user input" in report.local_compile.detail


@pytest.mark.parametrize(("pool", "shape", "options", "expected"), [
    (nn.AvgPool1d, (1, 3, 8), {"padding": 1}, "unsupported"),
    (nn.AvgPool2d, (1, 3, 8, 8), {"padding": 1}, "unsupported"),
    (nn.AvgPool2d, (1, 3, 8, 8), {"ceil_mode": True}, "unsupported"),
    (nn.AvgPool2d, (1, 3, 8, 8), {"padding": 1, "divisor_override": 9}, "supported"),
    (nn.AvgPool2d, (1, 3, 8, 8), {}, "supported"),
    (nn.AvgPool1d, (1, 3, 8), {"ceil_mode": True, "stride": 1}, "supported"),
    (nn.AvgPool2d, (1, 3, 8, 8), {"ceil_mode": True, "stride": 1}, "supported"),
    (nn.AvgPool2d, (1, 3, 8, 8), {"ceil_mode": True, "include_pad": True}, "unsupported"),
    (nn.AvgPool2d, (1, 3, 8, 8), {"ceil_mode": True, "divisor_override": 9}, "supported"),
])
def test_avg_pool_divisor(pool, shape, options, expected, belfort):
    options = dict(options)
    stride = options.pop("stride", 2)
    include_pad = options.pop("include_pad", False)
    model = pool(3, stride=stride, count_include_pad=include_pad, **options).eval()
    report = check_model(model, torch.zeros(shape), local_compile=True)
    assert report.verdict == expected
    assert report.local_compile.status == ("rejected" if expected == "unsupported" else "accepted")
    assert not report.local_compile.mismatches
    if stride != 1 and options.get("ceil_mode") and expected == "unsupported":
        assert "ceil_mode=False" in report.operations[0].fix
        assert "count_include_pad=True" not in report.operations[0].fix


def test_unknown_does_not_become_supported_after_local_acceptance(belfort):
    report = check_model(nn.AdaptiveAvgPool2d(2).eval(), torch.zeros(1, 2, 8, 8),
                         local_compile=True)
    assert report.verdict == "unknown"
    assert "not arbitrary output sizes" in report.operations[0].reason
    assert report.local_compile.status == "accepted"
    assert "Static unknowns" in report.local_compile.detail


@pytest.mark.parametrize(("op", "apply"), [
    ("split", lambda x: x.split(2, dim=-1)[0]),
    ("split_with_sizes", lambda x: x.split([2, 2], dim=-1)[0]),
    ("chunk", lambda x: x.chunk(2, dim=-1)[0]),
    ("unbind", lambda x: x.unbind(dim=-1)[0]),
    ("expand", lambda x: x.expand(3, -1)),
    ("expand_as", lambda x: x.expand_as(torch.ones(3, 4))),
])
def test_fixed_slice_and_broadcast_ops(op, apply):
    class Model(nn.Module):
        def forward(self, x):
            return apply(x)

    report = check_model(Model().eval(), torch.ones(1, 4))
    operation = next(entry for entry in report.operations if entry.op.startswith(f"aten.{op}."))
    assert operation.status == "supported"
    projections = {entry.status for entry in report.operations if entry.op == str(operator.getitem)}
    assert projections == (set() if op.startswith("expand") else {"supported"})


@pytest.mark.parametrize(("value", "status", "depth"), [(1, "supported", 1), (2, "unknown", 0)])
def test_addcmul_unit_scale(value, status, depth):
    class Model(nn.Module):
        def forward(self, x):
            return torch.addcmul(x, x, x, value=value)

    report = check_model(Model().eval(), torch.ones(1, 4))
    assert report.verdict == status
    assert report.fhe_cost.sequential_depth == depth


@pytest.mark.parametrize(("encrypted_factor", "expected"), [
    ("shallow", (4, "low")),
    ("deep", (5, "medium")),
    (None, (4, "low")),
])
def test_addcmul_depth_only_charges_the_encrypted_product(encrypted_factor, expected):
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("plain", torch.ones(1, 4))

        def forward(self, x):
            accumulator = x
            for _ in range(4):
                accumulator = accumulator * x
            factor = {"shallow": x, "deep": accumulator, None: self.plain}[encrypted_factor]
            return torch.addcmul(accumulator, self.plain, factor)

    report = check_model(Model().eval(), torch.ones(1, 4))
    assert report.operations[-1].op == "aten.addcmul.default"
    assert (report.fhe_cost.sequential_depth, report.fhe_cost.bootstrap_risk) == expected


def test_scaled_dot_product_attention_is_blocked():
    class Model(nn.Module):
        def forward(self, x):
            return torch.nn.functional.scaled_dot_product_attention(x, x, x)

    report = check_model(Model().eval(), torch.ones(1, 1, 4, 4))
    assert report.verdict == "unsupported"
    assert "softmax" in report.operations[0].reason


def test_local_mismatch(belfort, monkeypatch):
    def compile_model(*args, **kwargs):
        raise belfort.CompileError(
            "the model uses operations that the Belfort compiler does not support:\n"
            "  - Another op [linalg.other] at /model.py:10"
        )

    monkeypatch.setattr(belfort, "compile", compile_model)
    report = check_model(nn.MaxPool2d(2).eval(), torch.zeros(1, 1, 4, 4), local_compile=True)
    assert report.local_compile.mismatches == (
        "Local rejection not predicted by the static blocker rules: linalg.other.",
        "Static blocker not named in local diagnostics: max_pool2d.",
    )


def test_cli_terminal_and_json(tmp_path, capsys, belfort):
    with redirect_stdout(io.StringIO()) as output:
        assert main([str(EXAMPLES / "fraud_mlp.py"), "--compile"]) == 0
    assert "FraudMLP: supported" in output.getvalue()
    assert "Local compile: accepted" in output.getvalue()

    file = tmp_path / "model.py"
    file.write_text("import torch\nprint('model log')\n"
                    "model = torch.nn.Sequential(torch.nn.ReLU(), torch.nn.Softmax(1))\n"
                    "example_input = torch.ones(1, 3)\n")
    assert main([str(file), "--json"]) == 1
    captured = capsys.readouterr()
    assert "model log" in captured.err
    report = json.loads(captured.out)
    assert report["verdict"] == "unsupported"
    assert report["counts"] == {"needs-approximation": 1, "unsupported": 1}
    assert report["depth"] is None
