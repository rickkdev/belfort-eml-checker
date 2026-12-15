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
The report leaves compiled depth unset; the separate FHE cost estimate below
is not a CKKS level count.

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
  is implemented directly against its encryption library. No graph, weights,
  or configuration sufficient to reproduce it exactly were found in the
  public [eml-examples](https://github.com/belfortlabs/eml-examples) branch or
  release tags, the SDK, or the docs. Belfort documents that catalog
  artifacts exclude server code and weights. The reported ~29 ms encrypted
  latency was not verified and does not apply to the local fixture.

## Tests

Run the bundled tests, including both published MNIST models (MLP and LoLA),
stock torchvision ResNet-18, the example tabular fraud MLP, and a standard
CIFAR ResNet-20:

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

`examples/cifar_resnet20.py` is a **standard CIFAR ResNet-20, NOT Belfort's own
model**. It uses untrained weights, follows [He et al. (2016), §4.2](https://arxiv.org/abs/1512.03385)
with three basic blocks at each of 16, 32, and 64 channels, and uses option-B
projection shortcuts at the two stage transitions. It returns logits after
global average pooling. The checker flags 19 ReLUs as needing approximation,
and the local SDK accepts the graph for MLIR export; this does not establish
encrypted compatibility or latency.

MIT licensed; not affiliated with Belfort.

## Model atlas website

A searchable catalog of Hugging Face, timm, torchvision, torchaudio and ONNX Model Zoo
entries across image, audio, tabular, text and other modalities. **Untrained local
fixtures** cover tabular MLPs, waveforms, sensor inputs and pooling precomputed text
embeddings (not tokenization or embedding lookup).
It constructs bounded, installed architectures with **random weights** and
runs this library's static checker. It does not download
weights, execute Hub code, call Belfort, or claim encrypted compatibility.

```sh
uv venv --python 3.12 && uv pip install --torch-backend=cpu -e '.[web,test]'
.venv/bin/belfort-model-catalog --port 8000
```

Open `http://localhost:8000`. Search by name/architecture, filter by static verdict
and parameter count, source and input type, inspect operation reports, and export the
filtered shortlist across all pages as JSON. Paste a Hugging Face model root link, a collection
link, or a `/models?search=…` listing URL. Listings preserve library, author, task
and sort filters, following at most two pages of eight results. Collections
remain capped at 12 models. Native Transformers text and audio architectures
are screened using only revision-pinned public config JSON (no remote code or weights).
The native class is instantiated on the meta device to check the 15M parameter limit
before allocating random weights. Reports cover one fixed-shape forward pass
without KV caching, not model-repository wrappers or preprocessing. Other Hub models, including
unsupported tabular libraries, remain metadata-only, never assumed compatible.

**Refresh catalog** starts a background job. The page shows progress as rows
are saved, and the catalog stays searchable during discovery and analysis.
Refresh indexes up to 3,000 public Hub entries across timm, targeted audio,
text and tabular listings, and broader listings. It also discovers installed
timm architectures, ONNX Model Zoo manifest metadata, selected torchvision and
torchaudio architectures, and local fixtures. Install `.[web,audio,test]` for
the optional torchaudio analyzer. ONNX records are metadata
only. Discovery is not an exhaustive Hub index, and saved rows remain available
if an upstream request fails. Unchanged analyses are reused.

For a synchronous run, use `.venv/bin/belfort-model-catalog --refresh`.
For a smaller run, add `--sources hf onnx timm --max-hf 150 --max-timm 10`;
add `--force` to rerun unchanged analyses.
Use `--sources hf-text-audio` to discover more text and audio entries and continue
screening already saved models. Each text/audio pass has a 180-second budget,
and each graph worker has a 75-second timeout (or less if the pass is ending).
Transformers workers also have a 2 GiB virtual-memory ceiling. On systems that
cannot enforce it, those Transformers entries appear under **Not verifiable**.

To publish the saved catalog without a Python server, export a read-only snapshot:

```sh
.venv/bin/belfort-model-catalog --refresh
.venv/bin/belfort-model-catalog --export-static .work/model-atlas
.venv/bin/python -m http.server 8000 --bind 127.0.0.1 --directory .work/model-atlas
```

Preview at <http://127.0.0.1:8000> and deploy `.work/model-atlas` as the root
of a static Vercel project (no build command). Search, filters, reports and JSON
shortlist export work on the hosted snapshot. Refresh and Hugging Face link
checks require the local Python server; re-export and redeploy to publish updates.

Image analysis is limited to named, installed timm/torchvision architectures with ≤15M parameters,
≤2,000 classes, fixed RGB inputs ≤256×256, and 75 seconds per architecture in a
separate process. Local fixtures use fixed numeric-feature and sensor inputs.
Reports record immutable Hub revisions and installed implementation versions
(or a fixture source hash). EML is not image-only; graph operations determine
compatibility, not input modality.
The catalog stores its data in `.work/catalog.sqlite3`; set `CATALOG_DB` to keep
it outside a deployment directory. No shared/private credentials are required.
The server binds to loopback by default. For an authenticated hosting proxy,
use `--host 0.0.0.0`; the catalog has shared edits, not per-user accounts.

**Passes static check** means the locally checked graph had no unsupported or unknown operations. Approximation
targets still need calibration and held-out accuracy validation. Trained-model
equivalence, local MLIR compilation, packing, CKKS depth, encrypted performance,
and bootstrapping are **not verified**. A fixed architecture can have several
weight variants; each repository keeps its own metadata and revision.

**Estimated FHE cost.** The atlas counts encrypted graph operations flagged as
polynomial approximation targets and estimates the longest sequential path
through the exported graph. It charges one unit for each recognized multiplication
(including linear, matrix multiply, and convolution) and two units per flagged
approximation as a low-degree polynomial proxy. At each merge it uses the
maximum incoming depth, not the sum: the total approximation count alone
overstates sequential depth when branches run in parallel. Operations without
an assigned weight, including unmodeled blockers, do not add depth.

Bootstrap risk is a local screening heuristic: **low** for depth 0–4,
**medium** for 5–8, and **high** for 9+. These bands are chosen to distinguish
short, moderate, and longer chains; they are not Belfort thresholds. The
[compilation pipeline](https://eml.belfortlabs.com/docs/concepts/compilation-pipeline)
and SDK 0.3.0 place actual CKKS parameter selection and bootstrapping in the
server-side compile stage. Until that stage, the count, depth, and risk are
static estimates, not proof of encrypted compatibility. Older or metadata-only
rows without cost data show **Not estimated**.

Source documentation: [timm](https://huggingface.co/docs/timm) and
[torchvision](https://pytorch.org/vision/stable/models.html).
