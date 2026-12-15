"""Export a model, classify its operations, and optionally compare with local MLIR."""

from collections import Counter
from dataclasses import asdict, dataclass
from importlib.metadata import PackageNotFoundError, version
from inspect import Parameter, signature
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Sequence, get_type_hints
import warnings

import torch
from torch.export import ExportedProgram
from torch.export.graph_signature import InputKind
from torch.fx import Node

from ._name import NAME
from .rules import DOC, arg, classify, exact_multiplicative_variant, unknown

Sample = torch.Tensor | tuple[torch.Tensor, ...]
BELFORT_VERSION = "0.3.0"
DEPTH_REASON = (
    "Not computable from the local SDK: compile() emits Linalg MLIR, while HEIR selects "
    "CKKS levels and bootstrapping in Belfort's server-side stage. "
    "See belfort_ml/_compile/__init__.py:50-70 and belfort_ml/types.py:6-25; "
    f"{DOC}"
)
SDK_REJECTION = "the model uses operations that the Belfort compiler does not support:"
MULTIPLICATION_DEPTH = 1
APPROXIMATION_DEPTH = 2
LOW_DEPTH_LIMIT = 4
MEDIUM_DEPTH_LIMIT = 8
MULTIPLICATIONS = frozenset("""
    mul square linear matmul mm bmm addmm baddbmm mv dot einsum
    convolution _convolution conv1d conv2d conv3d conv_transpose1d conv_transpose2d conv_transpose3d
""".split())


@dataclass(frozen=True)
class Operation:
    node: str
    layer: str
    op: str
    encrypted: bool
    status: str
    reason: str
    source: str
    fix: str | None
    accuracy: str | None


@dataclass(frozen=True)
class LocalCompile:
    status: str
    detail: str
    mismatches: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class FHECostEstimate:
    approximation_ops: int
    sequential_depth: int
    bootstrap_risk: str
    low_depth_limit: int = LOW_DEPTH_LIMIT
    medium_depth_limit: int = MEDIUM_DEPTH_LIMIT


@dataclass(frozen=True)
class Report:
    model: str
    operations: tuple[Operation, ...]
    local_compile: LocalCompile
    depth: int | None = None
    depth_reason: str = DEPTH_REASON
    fhe_cost: FHECostEstimate | None = None

    @property
    def verdict(self) -> str:
        statuses = {op.status for op in self.operations}
        for status in ("unsupported", "unknown", "needs-approximation"):
            if status in statuses:
                return status
        return "supported"

    def to_dict(self) -> dict:
        return {**asdict(self), "verdict": self.verdict,
                "counts": dict(Counter(op.status for op in self.operations))}


def _secret_names(
    program: ExportedProgram, model: torch.nn.Module | None, args: tuple[torch.Tensor, ...],
) -> set[str]:
    names = [s.arg.name for s in program.graph_signature.input_specs
             if s.kind == InputKind.USER_INPUT]
    annotated = {n.name for n in program.graph.nodes if n.op == "placeholder" and
                 "secret.secret" in n.meta.get("mlir.arg_attrs", {})}
    if model is not None:
        try:
            hints = get_type_hints(model.forward, include_extras=True)
        except (TypeError, NameError):
            return set(names)
        markers = {
            name for name, hint in hints.items() if name != "return" and
            any(isinstance(marker, type) and marker.__module__ == "belfort_ml._compile._annotations"
                and marker.__name__ == "Secret" for marker in getattr(hint, "__metadata__", ()))
        }
        if markers:
            sig = signature(model.forward)
            if any(param.kind == Parameter.VAR_POSITIONAL and param.name in markers
                   for param in sig.parameters.values()):
                return set(names)
            bound = sig.bind(*args).arguments
            parameters = [
                param for param, value in bound.items()
                for _ in range(len(value) if sig.parameters[param].kind == Parameter.VAR_POSITIONAL else 1)
            ]
            if len(parameters) != len(names):
                return set(names)
            annotated.update(exported for param, exported in zip(parameters, names, strict=True)
                             if param in markers)
    return annotated or set(names)


def _multiplication_depth(node: Node, depths: dict[Node, int], encrypted: set[Node]) -> int:
    depth = depths[node]
    schema = getattr(node.target, "_schema", None)
    if schema is None or not schema.name.startswith("aten::"):
        return depth
    op = schema.name.split("::", 1)[1].removesuffix("_")
    if op not in MULTIPLICATIONS and not exact_multiplicative_variant(node, op):
        return depth
    if op == "addcmul":
        factors = (arg(node, "tensor1", 1), arg(node, "tensor2", 2))
        if not any(factor in encrypted for factor in factors):
            return depth
        return max(depth, max(depths[factor] for factor in factors) + MULTIPLICATION_DEPTH)
    return depth + MULTIPLICATION_DEPTH


def _compare(
    model: torch.nn.Module, sample: Sample, calibration: Sequence[Sample] | None,
    predictions: dict[str, tuple[str, ...]], undecided: tuple[str, ...],
) -> LocalCompile:
    try:
        installed = version("belfort-ml")
        if installed != BELFORT_VERSION:
            return LocalCompile("unavailable", f"Need belfort-ml {BELFORT_VERSION}; found {installed}.")
        import belfort_ml
    except (PackageNotFoundError, ImportError, OSError) as exc:
        return LocalCompile("unavailable", f"Install {NAME}[compile] to run local MLIR: {exc}")

    with TemporaryDirectory(prefix=f"{NAME}-") as directory, warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always", belfort_ml.MultiCiphertextWarning)
        try:
            belfort_ml.compile(
                model, sample, "checked_model", Path(directory),
                calibration_inputs=list(calibration) if calibration is not None else None,
            )
        except belfort_ml.CompileError as exc:
            detail = str(exc)
            status = "rejected" if detail.startswith(SDK_REJECTION) else "error"
        else:
            status, detail = "accepted", "Emitted Linalg MLIR locally; encrypted lowering was not run."
    mismatches = []
    if status == "accepted" and predictions:
        mismatches.append(f"Local compiler accepted despite static blockers: {', '.join(predictions)}.")
    elif status == "rejected":
        categories = {line[4:].split(" at ", 1)[0].rsplit(" [", 1)[-1].removesuffix("]")
                      for line in detail.splitlines() if line.startswith("  - ")}
        expected = {kind for kinds in predictions.values() for kind in kinds}
        for category in sorted(categories - expected):
            mismatches.append(f"Local rejection not predicted by the static blocker rules: {category}.")
        for node, kinds in predictions.items():
            if not categories.intersection(kinds):
                mismatches.append(f"Static blocker not named in local diagnostics: {node}.")
    if status in {"accepted", "rejected"} and undecided:
        detail += "\nStatic unknowns (local result is model-wide): " + ", ".join(undecided) + "."
    return LocalCompile(status, detail, tuple(mismatches), tuple(dict.fromkeys(
        str(w.message) for w in seen if issubclass(w.category, belfort_ml.MultiCiphertextWarning)
    )))


def check_model(
    model: torch.nn.Module | ExportedProgram,
    example_input: Sample | None = None,
    *,
    local_compile: bool = False,
    calibration_inputs: Sequence[Sample] | None = None,
) -> Report:
    """Check a fixed-shape PyTorch model; a module must already be in eval mode."""
    module = None
    args = ()
    if isinstance(model, ExportedProgram):
        if example_input is not None:
            raise ValueError("An ExportedProgram already contains an input signature.")
        program = model
        name = "ExportedProgram"
    elif isinstance(model, torch.nn.Module):
        module = model
        if any(child.training for child in module.modules()):
            raise ValueError("Put the model in inference mode with model.eval() before checking.")
        if example_input is None:
            raise ValueError("An example_input tensor or tuple is required for an nn.Module.")
        args = (example_input,) if isinstance(example_input, torch.Tensor) else example_input
        program = torch.export.export(module, args, strict=False)
        name = type(module).__name__
    else:
        raise TypeError("Expected an nn.Module or torch.export.ExportedProgram.")

    names = _secret_names(program, module, args)
    encrypted: set[Node] = set()
    operations = []
    predictions = {}
    depths: dict[Node, int] = {}
    approximation_ops = 0
    for node in program.graph.nodes:
        depth = max((depths[parent] for parent in node.all_input_nodes), default=0)
        depths[node] = depth
        if (node.op == "placeholder" and node.name in names) or any(
            parent in encrypted for parent in node.all_input_nodes
        ):
            encrypted.add(node)
        if node.op not in {"call_function", "call_method", "call_module"}:
            continue
        rule = classify(node, encrypted)
        if program.range_constraints and rule.status != "unknown":
            rule = unknown("Belfort documents fixed input shapes, not symbolic export dimensions.", DOC)
        if node in encrypted:
            if rule.status == "needs-approximation":
                approximation_ops += 1
                depths[node] += APPROXIMATION_DEPTH
            else:
                depths[node] = _multiplication_depth(node, depths, encrypted)
        stack = node.meta.get("nn_module_stack") or {}
        layer = list(stack.values())[-1][0] if stack else ""
        operations.append(Operation(
            node.name, layer or "<root>", str(node.target), node in encrypted,
            rule.status, rule.reason, rule.source, rule.fix, rule.accuracy,
        ))
        if rule.status == "unsupported":
            predictions[node.name] = rule.diagnostics

    if not local_compile:
        local = LocalCompile("not-requested", "Use --compile or local_compile=True.")
    elif module is None:
        local = LocalCompile("unavailable", "Belfort's public local compile API requires an nn.Module.")
    else:
        undecided = tuple(op.node for op in operations if op.status == "unknown")
        local = _compare(module, example_input, calibration_inputs, predictions, undecided)
    depth = max(depths.values(), default=0)
    risk = "low" if depth <= LOW_DEPTH_LIMIT else "medium" if depth <= MEDIUM_DEPTH_LIMIT else "high"
    estimate = FHECostEstimate(approximation_ops, depth, risk)
    return Report(name, tuple(operations), local, fhe_cost=estimate)
