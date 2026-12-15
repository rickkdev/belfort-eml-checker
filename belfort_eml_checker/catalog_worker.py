"""Bounded, weights-free architecture analysis in an isolated process."""

import json
import sys

TORCHVISION_ARCHITECTURES = (
    "resnet18", "mobilenet_v2", "mobilenet_v3_small", "mobilenet_v3_large",
    "shufflenet_v2_x0_5", "shufflenet_v2_x1_0", "shufflenet_v2_x1_5", "shufflenet_v2_x2_0",
    "squeezenet1_0", "squeezenet1_1", "efficientnet_b0", "efficientnet_b1",
    "efficientnet_b2", "efficientnet_b3", "mnasnet0_5", "mnasnet0_75", "mnasnet1_0", "mnasnet1_3",
    "regnet_x_400mf", "regnet_x_800mf", "regnet_x_1_6gf",
    "regnet_y_400mf", "regnet_y_800mf", "regnet_y_1_6gf",
)


class OutsideBounds(ValueError):
    pass


def analyze(config: dict) -> dict:
    source = config.get("source", "timm")
    architecture = config.get("architecture")
    classes = config.get("num_classes", 1000)
    if source == "timm":
        import timm
        allowed = timm.list_models()
    else:
        allowed = {"torchvision": TORCHVISION_ARCHITECTURES,
                   "reference": ("tabular_mlp", "sensor_cnn1d")}.get(source, ())
    if not isinstance(architecture, str) or architecture not in allowed:
        raise OutsideBounds("This architecture is not available in the installed analyzer.")
    shape = config.get("pretrained_cfg", {}).get("input_size", [3, 224, 224])
    if source == "timm" and config.get("use_default_input"):
        defaults = timm.get_pretrained_cfg(architecture)
        if defaults is not None:
            shape = list(defaults.input_size)
    if type(classes) is not int or not 1 <= classes <= 2000:
        raise OutsideBounds("The local analyzer supports 1–2,000 output classes.")
    if source != "reference" and (not isinstance(shape, list) or len(shape) != 3 or shape[0] != 3
            or any(type(n) is not int or not 1 <= n <= 256 for n in shape)):
        raise OutsideBounds("Expected an RGB input no larger than 256 × 256.")
    import torch
    from belfort_eml_checker import check_model

    torch.set_num_threads(2)
    torch.manual_seed(0)
    if source == "timm":
        # Check size without allocating weights for large architectures.
        try:
            with torch.device("meta"):
                probe = timm.create_model(architecture, pretrained=False, num_classes=classes)
        except (RuntimeError, NotImplementedError):
            # RegNet needs concrete configuration tensors, but its weights can
            # still be meta tensors when the device is passed explicitly.
            probe = timm.create_model(architecture, pretrained=False, num_classes=classes, device="meta")
        if sum(p.numel() for p in probe.parameters()) > 15_000_000:
            raise OutsideBounds("This model exceeds the 15M parameter analysis limit.")
        del probe
        torch.manual_seed(0)
        model = timm.create_model(architecture, pretrained=False, num_classes=classes)
        implementation = "timm " + timm.__version__
    elif source == "torchvision":
        import torchvision
        model = torchvision.models.get_model(architecture, weights=None, num_classes=classes)
        implementation = "torchvision " + torchvision.__version__
    else:
        from belfort_eml_checker.catalog_references import reference_model
        model, shape, implementation = reference_model(architecture)
    model.eval()
    parameters = sum(p.numel() for p in model.parameters())
    if parameters > 15_000_000:
        raise OutsideBounds("This model exceeds the 15M parameter analysis limit.")
    report = check_model(model, torch.zeros(1, *shape)).to_dict()
    # Repeated operations share a rule; keep evidence readable and bounded.
    unique = {}
    for op in report["operations"]:
        key = (op["op"], op["status"], op["reason"])
        if key not in unique:
            unique[key] = {**op, "occurrences": 0}
        unique[key]["occurrences"] += 1
    report["operations"] = list(unique.values())
    return {"report": report, "parameters": parameters, "input_shape": [1, *shape],
            "implementation": implementation}


if __name__ == "__main__":
    try:
        if sys.argv[1:] == ["--list-timm"]:
            import timm
            result = timm.list_models()
        else:
            result = analyze(json.loads(sys.stdin.read(16384)))
    except OutsideBounds as exc:
        result = {"error": str(exc), "skipped": True}
    except Exception as exc:
        result = {"error": f"Local analysis unavailable: {type(exc).__name__}: {str(exc)[:300]}"}
    print(json.dumps(result))
