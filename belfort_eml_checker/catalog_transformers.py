"""Config-only adapters for a fixed set of installed Transformers models."""

import math


MODELS = {
    "bert": ("Bert", "Model", "ForMaskedLM", "ForSequenceClassification", "ForTokenClassification", "ForQuestionAnswering"),
    "distilbert": ("DistilBert", "Model", "ForMaskedLM", "ForSequenceClassification", "ForTokenClassification", "ForQuestionAnswering"),
    "roberta": ("Roberta", "Model", "ForMaskedLM", "ForSequenceClassification", "ForTokenClassification", "ForQuestionAnswering"),
    "wav2vec2": ("Wav2Vec2", "Model", "ForCTC", "ForSequenceClassification"),
    "hubert": ("Hubert", "Model", "ForCTC", "ForSequenceClassification"),
}
AUTO_MODELS = {
    suffix: "AutoModel" + ("" if suffix == "Model" else suffix)
    for _, *suffixes in MODELS.values() for suffix in suffixes
}
ARCHITECTURES = {prefix + suffix: (kind, AUTO_MODELS[suffix])
                 for kind, (prefix, *suffixes) in MODELS.items() for suffix in suffixes}
AUDIO_MODELS = {"wav2vec2", "hubert"}
METADATA = {"_name_or_path", "name_or_path", "transformers_version", "torch_dtype", "dtype", "_commit_hash"}
INTEGER_CAPS = {
    "num_hidden_layers": 12, "n_layers": 12, "hidden_size": 768, "dim": 768,
    "intermediate_size": 3072, "hidden_dim": 3072, "vocab_size": 65_536,
    "max_position_embeddings": 4096, "n_heads": 16, "num_attention_heads": 16,
    "num_conv_pos_embeddings": 128, "num_conv_pos_embedding_groups": 32,
}
CONV_CAPS = {"conv_dim": 512, "conv_stride": 16, "conv_kernel": 64}
LEGACY_AUDIO_DROPOUT = {"feat_extract_dropout", "hidden_dropout_prob"}


class OutsideBounds(ValueError):
    pass


def model_choice(config):
    kind = config.get("model_type")
    if not isinstance(kind, str) or kind not in MODELS or config.get("auto_map"):
        return None
    names = config.get("architectures", [MODELS[kind][0] + "Model"])
    if not isinstance(names, list) or len(names) != 1 or not isinstance(names[0], str):
        return None
    allowed = ARCHITECTURES.get(names[0])
    return (names[0], allowed[1]) if allowed and allowed[0] == kind else None


def bounded_labels(key, labels):
    if not isinstance(labels, dict) or len(labels) > 2000:
        return False
    if key == "id2label":
        return all(index.isascii() and index.isdecimal() and len(index) <= 4
                   and isinstance(name, str) and len(name) <= 128 for index, name in labels.items())
    return all(len(name) <= 128 and type(index) is int and 0 <= index < 2000 for name, index in labels.items())


def transformer_model(config, max_parameters):
    import torch
    import transformers

    choice = model_choice(config)
    if choice is None:
        raise OutsideBounds("This Transformers architecture or task head has no installed config-only adapter.")
    _, factory = choice
    kind = config["model_type"]
    defaults = transformers.AutoConfig.for_model(kind).to_dict()
    options = {}
    for key, value in config.items():
        if key in METADATA or key in {"model_type", "architectures", "auto_map"}:
            continue
        if key == "gradient_checkpointing" and value is False:
            continue
        if kind in AUDIO_MODELS and key in LEGACY_AUDIO_DROPOUT and type(value) in (int, float) and 0 <= value <= 1:
            continue
        if key in CONV_CAPS:
            if (not isinstance(value, list) or not 1 <= len(value) <= 8
                    or any(type(n) is not int or not 1 <= n <= CONV_CAPS[key] for n in value)):
                raise OutsideBounds(f"Transformers config field {key} exceeds the analysis bounds.")
        elif key in {"id2label", "label2id"}:
            if not bounded_labels(key, value):
                raise OutsideBounds("The classification label map is outside the analysis bounds.")
        elif key in INTEGER_CAPS or key == "num_labels":
            if type(value) is not int or not 1 <= value <= INTEGER_CAPS.get(key, 2000):
                raise OutsideBounds(f"Transformers config field {key} exceeds the analysis bounds.")
        elif key in defaults:
            if value == defaults[key]:
                continue
            if (type(value) is int and abs(value) <= 65_536
                    or type(value) is float and math.isfinite(value) and abs(value) <= 100
                    or isinstance(value, str) and len(value) <= 128
                    or type(value) is bool or value is None):
                pass
            else:
                raise OutsideBounds(f"Transformers config field {key} is outside the analysis bounds.")
        else:
            raise OutsideBounds(f"Transformers config field {key} is not supported by the local adapter.")
        options[key] = value
    # Expose attention operations rather than an opaque fused attention kernel.
    config = transformers.AutoConfig.for_model(kind, **options)
    create = getattr(transformers, factory).from_config
    with torch.device("meta"):
        probe = create(config, trust_remote_code=False, attn_implementation="eager")
    if sum(p.numel() for p in probe.parameters()) > max_parameters:
        raise OutsideBounds("This model exceeds the 15M parameter analysis limit.")
    del probe
    torch.manual_seed(0)
    model = create(config, trust_remote_code=False, attn_implementation="eager")
    dtype, length = (torch.float32, 4096) if kind in AUDIO_MODELS else (torch.long, 16)
    return model, torch.zeros(1, length, dtype=dtype), "transformers " + transformers.__version__
