"""Command-line interface for trusted Python model files and exported programs."""

import argparse
from contextlib import redirect_stdout
import json
from pathlib import Path
import runpy
import sys

import torch

from .checker import Report, check_model
from ._name import NAME


def _load(path: Path):
    if path.suffix == ".pt2":
        return torch.export.load(path), None, None
    if path.suffix != ".py":
        raise ValueError("Expected a trusted .py model file or a torch.export .pt2 file.")
    sys.path.insert(0, str(path.resolve().parent))
    try:
        scope = runpy.run_path(str(path))
    finally:
        sys.path.pop(0)
    if "model" not in scope:
        raise ValueError("Define model and example_input in the Python file (see README).")
    model = scope["model"]
    if isinstance(model, torch.nn.Module):
        model.eval()
    return model, scope.get("example_input"), scope.get("calibration_inputs")


def _terminal(report: Report) -> str:
    lines = [f"{report.model}: {report.verdict} ({len(report.operations)} graph operations)"]
    for op in report.operations:
        lines.append(f"  [{op.status}] {op.layer} / {op.node}: {op.op}")
        if op.fix:
            lines.extend([f"    {op.reason}", f"    Fix: {op.fix}",
                          f"    Accuracy: {op.accuracy}", f"    Source: {op.source}"])
    lines.extend([f"Depth: {report.depth_reason}",
                  f"Local compile: {report.local_compile.status} — {report.local_compile.detail}"])
    lines.extend(f"  Warning: {w}" for w in report.local_compile.warnings)
    lines.extend(f"  Mismatch: {m}" for m in report.local_compile.mismatches)
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog=NAME, description=__doc__)
    parser.add_argument("model", type=Path, help="Python model file or exported .pt2 program")
    parser.add_argument("--json", action="store_true", help="emit a JSON report")
    parser.add_argument("--compile", action="store_true", help="also run Belfort's local MLIR frontend")
    options = parser.parse_args(argv)
    try:
        with redirect_stdout(sys.stderr):
            model, sample, calibration = _load(options.model)
            report = check_model(model, sample, local_compile=options.compile,
                                 calibration_inputs=calibration)
    except Exception as exc:
        if options.json:
            print(json.dumps({"error": str(exc), "type": type(exc).__name__}))
        else:
            print(f"{NAME}: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report.to_dict(), indent=2) if options.json else _terminal(report))
    if options.compile and report.local_compile.status in {"unavailable", "error"}:
        return 2
    if report.verdict in {"unsupported", "unknown"} or report.local_compile.status == "rejected":
        return 1
    return 0
