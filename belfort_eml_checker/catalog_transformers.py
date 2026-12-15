"""Config-only graphs from native Transformers classes, never Hub code."""

from inspect import signature
import math


METADATA = {"_name_or_path", "name_or_path", "transformers_version", "torch_dtype", "dtype", "_commit_hash",
            "task_specific_params", "forced_decoder_ids", "begin_suppress_tokens", "suppress_tokens"}
INTEGER_CAPS = {
    "n_layer": 48, "num_experts": 64, "num_local_experts": 64, "num_labels": 2000,
    "max_position_embeddings": 8192, "n_positions": 8192, "head_dim": 512,
}
LEGACY_AUDIO_TRAINING = {"feat_extract_dropout", "hidden_dropout_prob", "feat_extract_activation",
                         "freeze_feat_extract_train"}


class OutsideBounds(ValueError):
    pass


class ParameterLimit(OutsideBounds):
    def __init__(self, parameters):
        super().__init__("This model exceeds the 15M parameter analysis limit.")
        self.parameters = parameters


def bounded_labels(key, labels):
    if not isinstance(labels, dict) or len(labels) > 2000:
        return False
    if key == "id2label":
        return all(index.isascii() and index.isdecimal() and len(index) <= 4
                   and isinstance(name, str) and len(name) <= 128 for index, name in labels.items())
    return all(len(name) <= 128 and type(index) is int and 0 <= index < 2000 for name, index in labels.items())


def bounded_scalar(value, cap):
    return (type(value) is int and abs(value) <= cap
            or type(value) is float and math.isfinite(value) and abs(value) <= 100_000
            or isinstance(value, str) and len(value) <= 128
            or type(value) is bool or value is None)


def native_config(raw, transformers, depth=0):
    kind = raw.get("model_type")
    if depth > 2 or not isinstance(kind, str) or raw.get("auto_map") or raw.get("quantization_config"):
        raise OutsideBounds("This configuration requires custom code, quantization, or unsupported nested models.")
    try:
        template = transformers.AutoConfig.for_model(kind)
    except (ValueError, TypeError):
        from transformers.models.auto.configuration_auto import CONFIG_MAPPING
        if kind not in CONFIG_MAPPING or not CONFIG_MAPPING[kind].sub_configs:
            raise OutsideBounds("No native Transformers configuration is installed for this model type.") from None
        template = None
    config_class = type(template) if template is not None else CONFIG_MAPPING[kind]
    defaults = template.to_dict() if template is not None else transformers.PretrainedConfig().to_dict()
    options = {}
    for key, value in raw.items():
        if key in METADATA or key in {"model_type", "architectures", "auto_map"}:
            continue
        if key in {"use_cache", "gradient_checkpointing", "_attn_implementation"}:
            continue
        if kind.startswith(("wav2vec2", "hubert", "wavlm")) and key in LEGACY_AUDIO_TRAINING:
            continue
        if key == "input_channels" and kind == "whisper" and value == 1:
            continue
        if key == "n_ctx" and kind == "gpt2" and value == raw.get("n_positions"):
            continue
        cap = INTEGER_CAPS.get(key, 64 if key.endswith(("_layers", "_heads", "_depth")) else 2_000_000)
        if key in config_class.sub_configs and isinstance(value, dict):
            sub = native_config(value, transformers, depth + 1)
            options[key] = sub.to_dict()
            continue
        if key in {"id2label", "label2id"}:
            valid = bounded_labels(key, value)
        elif key in INTEGER_CAPS:
            valid = type(value) is int and 1 <= value <= cap
        elif key in defaults:
            if value == defaults[key]:
                continue
            valid = bounded_scalar(value, cap)
            if isinstance(defaults[key], (tuple, list)) and isinstance(value, list):
                valid = len(value) <= 32 and all(bounded_scalar(item, 4096) for item in value)
            if key in {"rope_scaling", "rope_parameters"} and isinstance(value, dict):
                valid = len(value) <= 16 and all(bounded_scalar(item, 131_072) for item in value.values())
        else:
            raise OutsideBounds(f"Transformers config field {key} is not supported by the local adapter.")
        if not valid:
            raise OutsideBounds(f"Transformers config field {key} exceeds the analysis bounds.")
        options[key] = value
    config = transformers.AutoConfig.for_model(kind, **options)
    config.use_cache = False
    config._attn_implementation = "eager"
    return config


def native_model_class(raw, config, transformers):
    from transformers.models.auto.modeling_auto import MODEL_MAPPING_NAMES

    names = raw.get("architectures", [MODEL_MAPPING_NAMES.get(config.model_type)])
    if (not isinstance(names, list) or len(names) != 1 or not isinstance(names[0], str)
            or len(names[0]) > 128 or not names[0].isidentifier()):
        raise OutsideBounds("Expected one native Transformers architecture.")
    model_class = getattr(transformers, names[0], None)
    if (not isinstance(model_class, type) or not model_class.__module__.startswith("transformers.models.")
            or not issubclass(model_class, transformers.PreTrainedModel)
            or model_class.config_class is not type(config)):
        raise OutsideBounds("No matching native Transformers architecture is installed.")
    return model_class


def graph_inputs(model, config, modality, torch):
    inputs = signature(model.forward).parameters
    audio = modality == "audio" or (modality == "other" and "input_ids" not in inputs)
    if "input_features" in inputs and audio:
        bins, length = getattr(config, "num_mel_bins", 0), 2 * getattr(config, "max_source_positions", 0)
        if not 1 <= bins <= 256 or not 1 <= length <= 4096:
            raise OutsideBounds("No bounded spectrogram input is available for this architecture.")
        names, samples = ["input_features"], [torch.zeros(1, bins, length)]
    elif "input_values" in inputs and audio:
        if config.model_type == "audio-spectrogram-transformer":
            length, bins = config.max_length, config.num_mel_bins
            patch, time_stride, freq_stride = config.patch_size, config.time_stride, config.frequency_stride
            if not (1 <= patch <= min(length, bins) and 1 <= length <= 2048 and 1 <= bins <= 256
                    and time_stride > 0 and freq_stride > 0
                    and (1 + (length - patch) // time_stride) * (1 + (bins - patch) // freq_stride) <= 4096):
                raise OutsideBounds("The spectrogram exceeds the analysis bounds.")
            names, samples = ["input_values"], [torch.zeros(1, length, bins)]
        else:
            names, samples = ["input_values"], [torch.zeros(1, 4096)]
    elif "input_ids" in inputs:
        names, samples = ["input_ids"], [torch.full((1, 16), int(config.pad_token_id == 0), dtype=torch.long)]
    else:
        raise OutsideBounds("No bounded text or audio input is available for this native forward signature.")
    if "decoder_input_ids" in inputs and config.is_encoder_decoder:
        names.append("decoder_input_ids")
        samples.append(torch.zeros(1, 4, dtype=torch.long))

    class Forward(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = model

        def forward(self, *args):
            return self.model(**dict(zip(names, args)))

    return Forward(), tuple(samples), "text" if names[0] == "input_ids" else "audio"


def transformer_model(raw, max_parameters, modality):
    import torch
    import transformers

    config = native_config(raw, transformers)
    model_class = native_model_class(raw, config, transformers)
    # Direct construction of an installed class has no remote-code resolution path.
    with torch.device("meta"):
        probe = model_class(config)
    parameters = sum(p.numel() for p in probe.parameters())
    if parameters > max_parameters:
        raise ParameterLimit(parameters)
    del probe
    torch.manual_seed(0)
    model, samples, input_type = graph_inputs(model_class(config), config, modality, torch)
    return model, samples, "transformers " + transformers.__version__, model_class.__name__, input_type
