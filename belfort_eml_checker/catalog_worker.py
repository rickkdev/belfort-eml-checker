"""Bounded, weights-free architecture analysis in an isolated process."""

import json
import sys

ARCHITECTURES = frozenset({
    "repvgg_a0", "repvgg_a1", "resnet18", "resnet10t", "resnet18d",
    "mobilenetv3_small_050", "mobilenetv3_small_075", "mobilenetv3_small_100",
    "mobilenetv3_large_100", "efficientnet_b0", "tf_efficientnet_b0",
    "ghostnet_050", "ghostnet_100", "mobilevit_xxs", "regnetx_002",
    "regnety_002", "mnasnet_050", "mnasnet_100", "rexnet_100",
    "resnet14t", "mobilenetv1_100", "mobilenetv2_035", "mobilenetv2_050",
    "mobilenetv2_075", "mobilenetv2_100", "mobilenetv2_140",
    "mobilenetv3_large_075", "mobilenetv4_conv_small", "mobilenetv4_conv_medium",
    "efficientnet_b1", "efficientnet_b2", "efficientnet_b3",
    "tf_efficientnet_b1", "tf_efficientnet_b2", "tf_efficientnet_b3",
    "ghostnet_130", "ghostnetv2_100", "ghostnetv3_100", "mnasnet_075",
    "mnasnet_140", "mnasnet_small", "regnetx_004", "regnetx_006", "regnetx_008",
    "regnety_004", "regnety_006", "regnety_008", "repvgg_a2",
})

TORCHVISION_ARCHITECTURES = (
    "resnet18", "mobilenet_v2", "mobilenet_v3_small", "mobilenet_v3_large",
    "shufflenet_v2_x0_5", "shufflenet_v2_x1_0", "shufflenet_v2_x1_5", "shufflenet_v2_x2_0",
    "squeezenet1_0", "squeezenet1_1", "efficientnet_b0", "efficientnet_b1",
    "efficientnet_b2", "efficientnet_b3", "mnasnet0_5", "mnasnet0_75", "mnasnet1_0", "mnasnet1_3",
    "regnet_x_400mf", "regnet_x_800mf", "regnet_x_1_6gf",
    "regnet_y_400mf", "regnet_y_800mf", "regnet_y_1_6gf",
)


def analyze(config: dict) -> dict:
    source = config.get("source", "timm")
    architecture = config.get("architecture")
    classes = config.get("num_classes", 1000)
    shape = config.get("pretrained_cfg", {}).get("input_size", [3, 224, 224])
    allowed = {"timm": ARCHITECTURES, "torchvision": TORCHVISION_ARCHITECTURES,
               "reference": ("tabular_mlp", "sensor_cnn1d")}
    if source not in allowed or architecture not in allowed[source]:
        raise ValueError("This architecture is not in the bounded local analyzer yet.")
    if type(classes) is not int or not 1 <= classes <= 2000:
        raise ValueError("The local analyzer supports 1–2,000 output classes.")
    if source != "reference" and (not isinstance(shape, list) or len(shape) != 3 or shape[0] != 3
            or any(type(n) is not int or not 1 <= n <= 256 for n in shape)):
        raise ValueError("Expected an RGB input no larger than 256 × 256.")
    import torch
    from belfort_eml_checker import check_model

    torch.set_num_threads(2)
    torch.manual_seed(0)
    if source == "timm":
        import timm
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
        raise ValueError("This model exceeds the 15M parameter analysis limit.")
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
        result = analyze(json.loads(sys.stdin.read(16384)))
    except Exception as exc:
        result = {"error": f"Local analysis unavailable: {type(exc).__name__}: {str(exc)[:300]}"}
    print(json.dumps(result))
