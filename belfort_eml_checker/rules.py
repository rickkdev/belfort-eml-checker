"""Conservative ATen rules for the Belfort ML 0.3.0 frontend."""

from dataclasses import dataclass
from operator import getitem

from torch.fx import Node

DOC = "https://eml.belfortlabs.com/docs/concepts/compilation-pipeline#what-compiles"
LINALG = "belfort-ml 0.3.0: belfort_ml/_compile/_supported_ops.py:17-43"
CHECKS = "belfort-ml 0.3.0: belfort_ml/_compile/_supported_ops.py:132-157"
APPROX = "belfort-ml 0.3.0: belfort_ml/_compile/_annotations.py:110-125"
INDEXED = "linalg.generic with linalg.index"
GATHER = "linalg.generic that gathers from encrypted data"
MULTI_DIM = "linalg.generic that reduces over several dimensions"


@dataclass(frozen=True)
class Rule:
    status: str
    reason: str
    source: str
    fix: str | None = None
    accuracy: str | None = None
    diagnostics: tuple[str, ...] = ()


SUPPORTED = Rule("supported", "Known lowering for typical inference operands.", f"{DOC}; {LINALG}")
PLAINTEXT = Rule("supported", "Operates only on plaintext; no encrypted-op restriction.", CHECKS)
EXACT = frozenset("""
    linear add sub mul neg flatten reshape view _unsafe_view squeeze unsqueeze
    permute transpose t slice select
""".split())
ELEMENTWISE = frozenset("""
    relu relu6 leaky_relu prelu gelu silu mish elu celu selu sigmoid hardsigmoid
    hardswish hardtanh hardshrink softshrink softplus threshold tanh erf logit
    exp exp2 expm1 log log1p log2 log10 sqrt rsqrt reciprocal pow sin cos tan
    asin acos atan atan2 sinh cosh asinh acosh atanh div remainder fmod abs sign
    floor ceil round trunc maximum minimum clamp clamp_min clamp_max where lerp
""".split())
MAX_POOL = {
    "max_pool1d": "linalg.pooling_ncw_max",
    "max_pool1d_with_indices": "linalg.pooling_ncw_max",
    "max_pool2d": "linalg.pooling_nchw_max",
    "max_pool2d_with_indices": "linalg.pooling_nchw_max",
}
SOFTMAX = {"softmax", "_softmax", "log_softmax", "_log_softmax"}
INDEXING = {"index", "index_select", "gather", "take", "take_along_dim"}
TRANSPOSED = {"conv_transpose1d", "conv_transpose2d", "conv_transpose3d"}
FIXED_SPLITS = {"split", "split_with_sizes", "chunk", "unbind"}
FIXED_SLICE = Rule("supported", "Fixed tensor slices and reshapes require no encrypted indexing.", f"{DOC}; {LINALG}")
BROADCAST = Rule("supported", "Fixed-shape expansion broadcasts values without tensor indexing.", f"{DOC}; {LINALG}")


def unknown(reason: str, source: str = LINALG) -> Rule:
    return Rule(
        "unknown", reason, source,
        "Run the local compiler on representative input; isolate this op if lowering fails.",
        "Not assessed; validate any replacement on held-out data.",
    )


def unsupported(reason: str, fix: str, accuracy: str, *diagnostics: str) -> Rule:
    return Rule("unsupported", reason, f"{DOC}; {CHECKS}", fix, accuracy, diagnostics)


def arg(node: Node, name: str, index: int, default=None):
    return node.kwargs.get(name, node.args[index] if len(node.args) > index else default)


def exact_multiplicative_variant(node: Node, op: str) -> bool:
    if op == "div":
        other = arg(node, "other", 1)
        return isinstance(other, (int, float)) and other != 0 and arg(node, "rounding_mode", 2) is None
    if op == "pow":
        exponent = arg(node, "exponent", 1)
        return isinstance(arg(node, "self", 0), Node) and type(exponent) is int and exponent == 2
    if op == "addcmul":
        value = arg(node, "value", 3, 1)
        return type(value) in (int, float) and value == 1 and all(
            isinstance(tensor, Node) and getattr(tensor.meta.get("val"), "is_floating_point", lambda: False)()
            for tensor in (arg(node, "self", 0), arg(node, "tensor1", 1), arg(node, "tensor2", 2))
        )
    return False


def shape(value):
    return getattr(value.meta.get("val"), "shape", None) if isinstance(value, Node) else None


def fixed_shape(value) -> bool:
    dims = shape(value)
    return dims is not None and all(type(dim) is int and dim > 0 for dim in dims)


def fixed_split(node: Node, op: str) -> bool:
    if not fixed_shape(arg(node, "self", 0)):
        return False
    if op == "unbind":
        return type(arg(node, "dim", 1, 0)) is int
    if type(arg(node, "dim", 2, 0)) is not int:
        return False
    sizes = arg(node, node.target._schema.arguments[1].name, 1)
    if isinstance(sizes, (tuple, list)):
        return all(type(size) is int and size > 0 for size in sizes)
    return type(sizes) is int and sizes > 0


def reduction(node: Node, op: str) -> Rule:
    dims = arg(node, "dim", 1)
    input_shape = shape(node.args[0])
    if input_shape is None or any(not isinstance(size, int) for size in input_shape):
        return unknown("Reduction needs a known static input shape.", CHECKS)
    dims = (dims,) if isinstance(dims, int) else dims or range(len(input_shape))
    if any(not isinstance(dim, int) for dim in dims):
        return unknown("Reduction dimensions are not static.", CHECKS)
    if not input_shape or sum(input_shape[dim] != 1 for dim in dims) <= 1:
        return SUPPORTED
    fix = (
        "Use nn.AdaptiveAvgPool2d(1) for a spatial mean (then reshape), "
        "or apply mean over one axis at a time."
        if op == "mean" else "Apply sum over one axis at a time, using keepdim=True until the end."
    )
    return unsupported(
        "Reduces over multiple non-singleton dimensions.",
        fix, "Mathematically equivalent if the same axes are reduced; roundoff can differ.",
        MULTI_DIM,
    )


def convolution(node: Node, op: str, encrypted: set[Node]) -> Rule:
    weight = arg(node, "weight", 1)
    if isinstance(weight, Node) and weight in encrypted:
        return unknown("The SDK allowlist is not evidence for encrypted filters.")
    weight_shape = shape(weight)
    if weight_shape is None or len(weight_shape) not in (3, 4):
        return unknown("Only static 1D/2D convolution filters are covered by these rules.")
    groups = arg(node, "groups", 8 if op == "convolution" else 6, 1)
    if groups == 1:
        return SUPPORTED
    out_channels, channels_per_group = weight_shape[:2]
    if all(isinstance(v, int) for v in (groups, out_channels, channels_per_group)):
        if groups == out_channels and channels_per_group == 1:
            return SUPPORTED
        return unsupported(
            "Not an ordinary or multiplier-one depthwise convolution.",
            "Use groups=1; expand fixed grouped weights into a block-diagonal dense kernel.",
            "Equivalent with block-diagonal weights; otherwise retrain. Dense kernels cost more.",
            "linalg.conv_2d_ngchw_gfchw",
        )
    return unknown("Cannot establish a supported group layout from the symbolic filter shape.")


def transposed_convolution() -> Rule:
    return unsupported(
        "Transposed convolution lowers to indexed Linalg.",
        "Replace with a model that uses ordinary Conv1d/2d; move final upsampling after decryption.",
        "Exact only if moving an unchanged terminal operation; architecture changes need retraining.",
        INDEXED,
    )


def classify(node: Node, encrypted: set[Node]) -> Rule:
    if node.target is getitem:
        parent, index = node.args
        if isinstance(parent, Node) and type(index) is int:
            parent_schema = getattr(parent.target, "_schema", None)
            if parent_schema is not None and parent_schema.name.startswith("aten::"):
                op = parent_schema.name.removeprefix("aten::")
                if op in FIXED_SPLITS and fixed_split(parent, op):
                    return FIXED_SLICE
    target = getattr(node.target, "_schema", None)
    if target is None or not target.name.startswith("aten::"):
        return unknown("Not an ATen op with a verified Belfort lowering.")
    op = target.name.split("::", 1)[1].removesuffix("_")
    secret = node in encrypted
    if op == "dropout" and arg(node, "train", 2) is False:
        return Rule(
            "supported",
            "Inference dropout is exactly the identity; no encrypted arithmetic is required.",
            "https://pytorch.org/docs/stable/generated/torch.nn.Dropout.html; "
            "torch.nn.Dropout.forward → torch.nn.functional.dropout(training=False)",
        )
    if op in TRANSPOSED or (op == "convolution" and arg(node, "transposed", 6)):
        return transposed_convolution()
    if op in SOFTMAX:
        return unsupported(
            "Softmax/log_softmax can lower to indexed Linalg, rejected even on plaintext.",
            "Return logits and run the same softmax/log_softmax after decryption if terminal.",
            "No model accuracy loss for identical terminal post-processing, apart from CKKS error.",
            INDEXED, "linalg.softmax",
        )
    if op == "scaled_dot_product_attention":
        return unsupported(
            "Scaled dot-product attention applies softmax to its scores, which can lower to indexed Linalg.",
            "Choose a softmax-free attention architecture and validate the replacement.",
            "Changing the attention mechanism can require retraining.",
            INDEXED, "linalg.softmax",
        )
    if op.startswith(("upsample_", "_upsample_")):
        if not secret:
            return unknown("Indexed Linalg can be rejected even on plaintext; lowering depends on the op.", CHECKS)
        return unsupported(
            "Belfort does not support encrypted upsampling.",
            "Move final interpolation after decryption, or redesign the internal resize stage.",
            "Identical interpolation when moved unchanged; redesign may require retraining.",
            INDEXED, GATHER,
        )
    if op == "embedding":
        if arg(node, "indices", 1) not in encrypted:
            return unknown("No verified lowering for an embedding lookup with fixed indices.", CHECKS)
        return unsupported(
            "Embedding lookup uses encrypted token IDs as indices.",
            "Supply precomputed embeddings as model inputs instead of looking up encrypted token IDs.",
            "Equivalent if the precomputed embeddings use the same table and token IDs.",
            INDEXED, GATHER,
        )
    if op in INDEXING:
        if not secret:
            return unknown("Tensor indexing may lower to indexed Linalg even on plaintext.", CHECKS)
        return unsupported(
            "Tensor indexing is not supported on encrypted operands.",
            "Replace fixed indices with slices or move dynamic selection after decryption if terminal.",
            "Equivalent if the same elements and order are preserved.",
            INDEXED, GATHER,
        )
    if op in MAX_POOL:
        if not secret:
            return PLAINTEXT
        layer = "AvgPool1d" if op.startswith("max_pool1d") else "AvgPool2d"
        return unsupported(
            "No encrypted maximum-pooling kernel in the local allowlist.",
            f"Use nn.{layer}, matching stride/padding and checking output shape.",
            "Changes feature values; validate and fine-tune or retrain. Average pooling returns no indices.",
            MAX_POOL[op],
        )
    if op in {"conv1d", "conv2d", "convolution"}:
        return convolution(node, op, encrypted)
    if op in {"mean", "sum"}:
        return reduction(node, op) if secret else PLAINTEXT
    if op in {"avg_pool1d", "avg_pool2d"}:
        padding = arg(node, "padding", 3, 0)
        padded = any(padding) if isinstance(padding, (list, tuple)) else bool(padding)
        ceil_mode = arg(node, "ceil_mode", 4, False)
        include_pad = arg(node, "count_include_pad", 5, True)
        divisor = arg(node, "divisor_override", 6) if op == "avg_pool2d" else None
        stride = arg(node, "stride", 2) or arg(node, "kernel_size", 1)
        non_unit_stride = any(s != 1 for s in stride) if isinstance(stride, (list, tuple)) else stride != 1
        if divisor is None and ceil_mode and non_unit_stride:
            return unsupported(
                "Ceil-mode average pooling with non-unit stride lowers to indexed Linalg.",
                "Use ceil_mode=False; if excluding nonzero padding, also remove padding or include it."
                + (" Alternatively, use a fixed divisor_override." if op == "avg_pool2d" else ""),
                "Can change the output shape or border averages; validate on held-out data.",
                INDEXED,
            )
        if divisor is None and not include_pad and padded:
            return unsupported(
                "Excluding nonzero padding from the divisor lowers to indexed Linalg.",
                "Set count_include_pad=True, or remove padding if the output shape permits.",
                "Changes border averages or output shape; validate on held-out data.",
                INDEXED,
            )
        return SUPPORTED
    if op == "adaptive_avg_pool2d":
        size = arg(node, "output_size", 1)
        return SUPPORTED if size in (1, [1, 1], (1, 1)) else unknown(
            "The docs explicitly cover global adaptive average pooling, not arbitrary output sizes.", DOC
        )
    if op in {"batch_norm", "_native_batch_norm_legit_no_training"}:
        if op == "_native_batch_norm_legit_no_training" or arg(node, "training", 5) is False:
            return SUPPORTED
        return unknown("Only inference BatchNorm with fixed running statistics is documented.", DOC)
    if op == "linear":
        weight = arg(node, "weight", 1)
        if isinstance(weight, Node) and weight in encrypted:
            return unknown("The supported nn.Linear case uses plaintext weights.")
    if op in EXACT or op == "square":
        return SUPPORTED
    if op in FIXED_SPLITS and fixed_split(node, op):
        return FIXED_SLICE
    if op in {"expand", "expand_as"} and fixed_shape(arg(node, "self", 0)) and fixed_shape(node):
        return BROADCAST
    if op == "addcmul" and exact_multiplicative_variant(node, op):
        return SUPPORTED
    if op in ELEMENTWISE:
        if not secret:
            return PLAINTEXT
        if exact_multiplicative_variant(node, op):
            return SUPPORTED
        if op == "div":
            return unknown(
                "The SDK annotates division for calibration but does not establish support for this divisor or mode.",
                f"{APPROX}; {LINALG}",
            )
        fix = (
            "Calibrate with representative inputs, or replace with a square (x * x) "
            "or a fitted low-degree polynomial and fine-tune."
            if "relu" in op else
            "Calibrate with representative inputs, or fit a low-degree polynomial over the observed range."
        )
        return Rule(
            "needs-approximation",
            "Listed by the SDK as a polynomial-calibration target; not a lowering guarantee.",
            f"{APPROX}; {DOC}", fix,
            "Error depends on the input range; outside that range it can be large. Validate the replacement.",
        )
    return unknown("No verified mapping from this ATen op to a supported Belfort lowering.")
