"""Bounded, weights-free architecture analysis in an isolated process."""

import json
import sys

from belfort_eml_checker.catalog_transformers import OutsideBounds, ParameterLimit, transformer_model

try:
    import resource
except ImportError:
    resource = None

TORCHVISION_ARCHITECTURES = (
    "resnet18", "mobilenet_v2", "mobilenet_v3_small", "mobilenet_v3_large",
    "shufflenet_v2_x0_5", "shufflenet_v2_x1_0", "shufflenet_v2_x1_5", "shufflenet_v2_x2_0",
    "squeezenet1_0", "squeezenet1_1", "efficientnet_b0", "efficientnet_b1",
    "efficientnet_b2", "efficientnet_b3", "mnasnet0_5", "mnasnet0_75", "mnasnet1_0", "mnasnet1_3",
    "regnet_x_400mf", "regnet_x_800mf", "regnet_x_1_6gf",
    "regnet_y_400mf", "regnet_y_800mf", "regnet_y_1_6gf",
)
TORCHAUDIO_ARCHITECTURES = {"wav2letter": "Wav2Letter", "wav2vec2_small": "wav2vec2_model",
                            "conv_tasnet_base": "conv_tasnet_base", "deepspeech_small": "DeepSpeech"}
MAX_PARAMETERS = 15_000_000
TRANSFORMERS_MEMORY_BYTES = 2 * 1024**3


def limit_transformers_memory():
    if not hasattr(resource, "RLIMIT_AS"):
        raise OutsideBounds("Native Transformers analysis requires a worker memory limit on this platform.")
    try:
        limits = resource.getrlimit(resource.RLIMIT_AS)
        cap = min([TRANSFORMERS_MEMORY_BYTES, *(limit for limit in limits if limit != resource.RLIM_INFINITY)])
        resource.setrlimit(resource.RLIMIT_AS, (cap, cap))
    except (OSError, ValueError) as exc:
        raise OutsideBounds("A Transformers worker memory limit could not be set.") from exc


def torchaudio_model(architecture, torch):
    try:
        import torchaudio
    except (ImportError, OSError) as exc:
        raise OutsideBounds("The torchaudio analyzer requires a working torchaudio installation.") from exc
    if architecture == "wav2letter":
        with torch.device("meta"):
            probe = torchaudio.models.Wav2Letter()
        parameters = sum(p.numel() for p in probe.parameters())
        if parameters > MAX_PARAMETERS:
            raise ParameterLimit(parameters)
        model = torchaudio.models.Wav2Letter()
        shape = (1, 1, 4096)
    elif architecture == "conv_tasnet_base":
        model = torchaudio.models.conv_tasnet_base()
        shape = (1, 1, 1024)
    elif architecture == "deepspeech_small":
        model = torchaudio.models.DeepSpeech(n_feature=64, n_hidden=128)
        shape = (1, 1, 16, 64)
    else:
        model = torchaudio.models.wav2vec2_model(
            extractor_mode="group_norm", extractor_conv_layer_config=[(32, 10, 5), (32, 3, 2)],
            extractor_conv_bias=False, encoder_embed_dim=32, encoder_projection_dropout=0,
            encoder_pos_conv_kernel=16, encoder_pos_conv_groups=4, encoder_num_layers=2,
            encoder_num_heads=4, encoder_attention_dropout=0, encoder_ff_interm_features=64,
            encoder_ff_interm_dropout=0, encoder_dropout=0, encoder_layer_norm_first=False,
            encoder_layer_drop=0, aux_num_out=40,
        )
        shape = (1, 1024)
    return model, torch.zeros(shape), "torchaudio " + torchaudio.__version__


def analyze(config: dict) -> dict:
    source = config.get("source", "timm")
    import torch
    from belfort_eml_checker import check_model

    torch.set_num_threads(2)
    torch.manual_seed(0)
    if source == "transformers":
        model, sample, implementation, architecture, input_type = transformer_model(
            config["config"], MAX_PARAMETERS, config.get("modality", "text"),
        )
    elif source == "torchaudio":
        architecture = config.get("architecture")
        if not isinstance(architecture, str) or architecture not in TORCHAUDIO_ARCHITECTURES:
            raise OutsideBounds("This torchaudio architecture is not available in the installed analyzer.")
        model, sample, implementation = torchaudio_model(architecture, torch)
    else:
        model, sample, implementation = installed_model(config, source, torch)
    model.eval()
    parameters = sum(p.numel() for p in model.parameters())
    if parameters > MAX_PARAMETERS:
        raise ParameterLimit(parameters)
    report = check_model(model, sample, local_compile=False).to_dict()
    # Repeated operations share a rule; keep evidence readable and bounded.
    unique = {}
    for op in report["operations"]:
        key = (op["op"], op["status"], op["reason"])
        if key not in unique:
            unique[key] = {**op, "occurrences": 0}
        unique[key]["occurrences"] += 1
    report["operations"] = list(unique.values())
    result = {"report": report, "parameters": parameters,
              "input_shape": list((sample[0] if isinstance(sample, tuple) else sample).shape),
              "implementation": implementation}
    if source == "transformers":
        result["architecture"] = architecture
        report["input_type"] = input_type
    return result


def installed_model(config, source, torch):
    from belfort_eml_checker.catalog_references import REFERENCE_MODELS, reference_model

    architecture = config.get("architecture")
    classes = config.get("num_classes", 1000)
    if source == "timm":
        import timm
        allowed = timm.list_models()
    else:
        allowed = {"torchvision": TORCHVISION_ARCHITECTURES,
                   "reference": REFERENCE_MODELS}.get(source, ())
    if not isinstance(architecture, str) or architecture not in allowed:
        raise OutsideBounds("This architecture is not available in the installed analyzer.")
    shape = config.get("pretrained_cfg", {}).get("input_size", [3, 224, 224])
    if source == "timm" and config.get("use_default_input"):
        defaults = timm.get_pretrained_cfg(architecture)
        if defaults is not None:
            shape = list(defaults.input_size)
    if type(classes) is not int or not 1 <= classes <= 2000:
        raise OutsideBounds("The local analyzer supports 1–2,000 output classes.")
    if source == "timm":
        # Check size without allocating weights for large architectures.
        try:
            with torch.device("meta"):
                probe = timm.create_model(architecture, pretrained=False, num_classes=classes)
        except (RuntimeError, NotImplementedError):
            # RegNet needs concrete configuration tensors, but its weights can
            # still be meta tensors when the device is passed explicitly.
            probe = timm.create_model(architecture, pretrained=False, num_classes=classes, device="meta")
        parameters = sum(p.numel() for p in probe.parameters())
        if parameters > MAX_PARAMETERS:
            raise ParameterLimit(parameters)
        del probe
    if source != "reference" and (not isinstance(shape, list) or len(shape) != 3 or shape[0] != 3
            or any(type(n) is not int or not 1 <= n <= 256 for n in shape)):
        raise OutsideBounds("Expected an RGB input no larger than 256 × 256.")
    if source == "timm":
        torch.manual_seed(0)
        model = timm.create_model(architecture, pretrained=False, num_classes=classes)
        implementation = "timm " + timm.__version__
    elif source == "torchvision":
        import torchvision
        model = torchvision.models.get_model(architecture, weights=None, num_classes=classes)
        implementation = "torchvision " + torchvision.__version__
    else:
        model, shape, implementation = reference_model(architecture)
    return model, torch.zeros(1, *shape), implementation


if __name__ == "__main__":
    try:
        if sys.argv[1:] == ["--list-timm"]:
            import timm
            result = timm.list_models()
        else:
            config = json.loads(sys.stdin.read(16384))
            if config.get("source") == "transformers":
                limit_transformers_memory()
            result = analyze(config)
    except ParameterLimit as exc:
        result = {"error": str(exc), "skipped": True, "parameters": exc.parameters}
    except OutsideBounds as exc:
        result = {"error": str(exc), "skipped": True}
    except MemoryError:
        result = {"error": "The isolated analyzer ran out of memory; this model could not be verified."}
    except Exception as exc:
        result = {"error": f"Local analysis unavailable: {type(exc).__name__}: {str(exc)[:300]}"}
    print(json.dumps(result))
