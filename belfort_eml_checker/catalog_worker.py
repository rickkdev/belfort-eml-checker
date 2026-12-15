"""Bounded, weights-free architecture analysis in an isolated process."""

import json
import sys

ARCHITECTURES = frozenset({
    "repvgg_a0", "repvgg_a1", "resnet18", "resnet10t", "resnet18d",
    "mobilenetv3_small_050", "mobilenetv3_small_075", "mobilenetv3_small_100",
    "mobilenetv3_large_100", "efficientnet_b0", "tf_efficientnet_b0",
    "ghostnet_050", "ghostnet_100", "mobilevit_xxs", "regnetx_002",
    "regnety_002", "mnasnet_050", "mnasnet_100", "rexnet_100",
})


def analyze(config: dict) -> dict:
    import torch
    import timm
    from belfort_eml_checker import check_model

    architecture = config.get("architecture")
    classes = config.get("num_classes", 1000)
    shape = config.get("pretrained_cfg", {}).get("input_size", [3, 224, 224])
    if architecture not in ARCHITECTURES:
        raise ValueError("This architecture is not in the bounded local analyzer yet.")
    if type(classes) is not int or not 1 <= classes <= 2000:
        raise ValueError("The local analyzer supports 1–2,000 output classes.")
    if (not isinstance(shape, list) or len(shape) != 3 or shape[0] != 3
            or any(type(n) is not int or not 1 <= n <= 256 for n in shape)):
        raise ValueError("Expected an RGB input no larger than 256 × 256.")
    torch.set_num_threads(2)
    torch.manual_seed(0)
    model = timm.create_model(architecture, pretrained=False, num_classes=classes).eval()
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
    return {"report": report, "parameters": parameters, "input_shape": [1, *shape]}


if __name__ == "__main__":
    try:
        result = analyze(json.loads(sys.stdin.read(16384)))
    except Exception as exc:
        result = {"error": f"Local analysis unavailable: {type(exc).__name__}: {str(exc)[:300]}"}
    print(json.dumps(result))
