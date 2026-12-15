# belfort-eml-checker

Check whether a PyTorch inference graph uses operations known to work with
Belfort EML. Get a layer-by-layer report, suggested fixes, and an optional
comparison with the Belfort ML **0.3.0** local compiler. Nothing is uploaded;
no API key, GPU, deploy, or credits are needed.

## Try it

From a clone with Python 3.12–3.14 and [uv](https://docs.astral.sh/uv/):

```sh
uv venv --python 3.12
uv pip install --torch-backend=cpu -e '.[compile]'
source .venv/bin/activate
belfort-eml-checker examples/fraud_mlp.py --compile
```

A trusted Python model file defines `model` (an `nn.Module`) and
`example_input` (one tensor or a tuple of positional tensors). It may also
define `calibration_inputs`, a sequence of representative samples with the
same input structure. The CLI sets modules to eval mode. You can also pass a
saved `torch.export` program (`.pt2`) for static checking. Only load files
you trust: a Python file runs as code, and an export is a serialized object.

Use `--json` for structured output. Exit codes: **0** = no static blockers or
unknowns (calibration may still be needed); **1** = static blocker/unknown or
local rejection; **2** = invalid input, export failure, or requested local
compile unavailable/failed for another reason.

## Python API

`from belfort_eml_checker import check_model`

`report = check_model(model.eval(), example_input, local_compile=True)`

Or pass an existing `ExportedProgram` to `check_model(program)`. Inspect
`report.operations`, `report.local_compile`, or call `report.to_dict()`.
Use fixed inference input shapes, normally batch size 1, and pass representative
`calibration_inputs=` when using approximated operations.

## What the report means

| Status | Meaning |
| --- | --- |
| `supported` | The pinned sources cover the ordinary lowering or the operation is a known plaintext-only case. This is not a guarantee for all operands or shapes. |
| `unsupported` | The documented or source-confirmed lowering is rejected. |
| `needs-approximation` | The SDK lists the operation as a polynomial-calibration target. This does not guarantee support for every variant or acceptable accuracy. |
| `unknown` | Available evidence is insufficient; the report cites what is missing. |

`--compile` calls only `belfort_ml.compile()`, in a temporary directory. It
reports model-wide MLIR acceptance/rejection, slot warnings, and differences
between the static blocker categories and the local diagnostics. The SDK
deduplicates diagnostics by lowered Linalg category, so a matching category
does not prove that every flagged ATen node was separately diagnosed.

**Depth:** not computable from the local SDK. It writes Linalg MLIR; the
server-side HEIR stage selects CKKS parameters and inserts bootstrapping.
The report leaves depth unset instead of counting PyTorch multiplications
and presenting that as a CKKS level count.

### Sources and unverified assumptions

- [Belfort's docs index](https://eml.belfortlabs.com/llms.txt),
  [agent skill](https://eml.belfortlabs.com/skills/belfort/SKILL.md), and
  [compilation pipeline](https://eml.belfortlabs.com/docs/concepts/compilation-pipeline).
- [belfort-ml 0.3.0](https://pypi.org/project/belfort-ml/0.3.0/) source:
  `belfort_ml/_compile/_supported_ops.py:17–73,108–196` defines the Linalg
  allowlist, secret propagation, reductions, and local diagnostic format;
  `_annotations.py:35–62,110–157` defines input secrecy and calibration
  targets; `_export.py:158–244` defines local MLIR export and slot warnings;
  `types.py:6–25` and `gateway_connector/models.py:148–157` show that
  CKKS levels are server metadata, not a local artifact.
- The static report sees the user-facing ATen graph before the SDK's Torch-MLIR
  decompositions. Mappings are deliberately limited to documented/common
  forms. It does not prove operand- or shape-specific backend support,
  packing feasibility, backend layout constraints, or compile success.
- The checker assumes exported user inputs are encrypted unless Belfort
  argument markers are present in the graph or resolvable on the module.
  Nested/higher-order graphs, arbitrary custom operators, and symbolic
  shapes have no verified support.
- Approximation errors, encrypted performance, ciphertext layout, actual
  depth and bootstrapping are not measured locally. Accuracy notes are
  qualitative; validate changes on real held-out inputs.
- Belfort's [catalog ResNet-20](https://eml.belfortlabs.com/docs/sdk/provider#catalog-models)
  is implemented directly against its encryption library. No corresponding
  PyTorch model was found in the v0.3.0 examples repository or SDK. It cannot
  be checked locally with the supplied sources; no substitute is claimed to
  be Belfort's model.

## Tests

Run the bundled tests, including both published MNIST models (MLP and LoLA),
stock torchvision ResNet-18, and the example tabular fraud MLP:

```sh
uv pip install --torch-backend=cpu -e '.[compile,test]'
git clone --branch v0.3.0 https://github.com/belfortlabs/eml-examples ../eml-examples
python -m pytest
```

Point `BELFORT_EXAMPLES` at the upstream checkout if it lives elsewhere.
The MNIST tests load trusted pickled models from that checkout. They skip
when it is missing; compiler comparison tests skip without the optional SDK.
The fraud model has untrained weights and is a compatibility fixture, not a
fraud detector.

MIT licensed; not affiliated with Belfort.
