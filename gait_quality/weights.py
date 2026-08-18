"""Build a model and load its checkpoint, refusing to do so partially.

``utils.load_weights`` keeps whichever checkpoint keys happen to match the model it was
handed, leaves everything else at its random initialisation, and prints a count. A wrong
``feature_vector_size`` or ``num_layers_regressor`` therefore yields *predictions* rather
than an error -- confident, plausible, and wrong.

This module is the strict replacement: any model parameter absent from the checkpoint, or
present with a different shape, is an error. Construction and loading live together
because the settings that decide the architecture are exactly the settings that must match
the checkpoint, and separating them is what allowed them to disagree.
"""

from __future__ import annotations

import copy
import logging

import torch

from models import ElderNet, Resnet

logger = logging.getLogger(__name__)

# Buffers rather than learned parameters: absent from older checkpoints without meaning
# anything is wrong.
OPTIONAL_KEY_SUFFIXES = (".num_batches_tracked",)

# ResNet-18 backbone output for 10-second epochs.
BACKBONE_OUTPUT_SIZE = 1024


def build_model(model_cfg, epoch_len: int = 10, device="cpu"):
    """Construct a model from a config block and load its checkpoint strictly.

    Args:
        model_cfg: Mapping with net/head/feature_vector_size/is_classification/
            is_regression/max_mu/num_layers_regressor/batch_norm/trained_model_path.
        epoch_len: Window length in seconds.
        device: Torch device.

    Raises:
        RuntimeError: the checkpoint does not fully match the constructed architecture.
    """
    get = model_cfg.get
    output_size = get("output_size", 1)
    is_classification = get("is_classification", False)
    is_regression = get("is_regression", False)

    backbone = Resnet(output_size=output_size, epoch_len=epoch_len)

    if get("net") == "ElderNet":
        model = ElderNet(
            backbone.feature_extractor,
            head=get("head", "fc"),
            non_linearity=True,
            linear_model_input_size=BACKBONE_OUTPUT_SIZE,
            linear_model_output_size=get("feature_vector_size", 128),
            output_size=output_size,
            is_classification=is_classification,
            is_regression=is_regression,
            max_mu=get("max_mu"),
            num_layers_regressor=get("num_layers_regressor"),
            batch_norm=get("batch_norm", False),
        )
    else:
        model = Resnet(
            output_size=output_size,
            epoch_len=epoch_len,
            is_classification=is_classification,
            is_regression=is_regression,
            max_mu=get("max_mu"),
            num_layers_regressor=get("num_layers_regressor"),
            batch_norm=get("batch_norm", False),
        )

    path = get("trained_model_path")
    if path:
        load_weights(path, model, device=device, name_start_idx=get("name_start_idx", 0))

    return copy.deepcopy(model).to(device, dtype=torch.float).eval()


def load_weights(weight_path, model, device="cpu", name_start_idx: int = 0) -> dict:
    """Load a checkpoint into ``model``, or raise explaining exactly what did not match.

    Args:
        weight_path: Checkpoint path.
        model: Model to load into, modified in place.
        device: Map location.
        name_start_idx: Number of leading dot-separated components to strip from
            checkpoint keys. 0 for every released checkpoint.

    Returns:
        Diagnostics: matched / missing / unused / shape_mismatched.

    Raises:
        RuntimeError: any required parameter is missing or shape-mismatched.
    """
    checkpoint = torch.load(weight_path, map_location=device)
    if not isinstance(checkpoint, dict):
        raise RuntimeError(
            f"{weight_path} does not contain a state dict (got {type(checkpoint).__name__})"
        )

    remapped = {".".join(key.split(".")[name_start_idx:]): value
                for key, value in checkpoint.items()}
    model_state = model.state_dict()

    matched, shape_mismatched = {}, {}
    for key, expected in model_state.items():
        if key not in remapped:
            continue
        found = remapped[key]
        if hasattr(found, "shape") and found.shape != expected.shape:
            shape_mismatched[key] = (tuple(expected.shape), tuple(found.shape))
        else:
            matched[key] = found

    missing = [k for k in model_state
               if k not in matched and k not in shape_mismatched
               and not k.endswith(OPTIONAL_KEY_SUFFIXES)]
    unused = sorted(set(remapped) - set(model_state))

    if shape_mismatched or missing:
        raise RuntimeError(_mismatch_message(
            weight_path, model, model_state, matched, missing, shape_mismatched, unused))

    model_state.update(matched)
    model.load_state_dict(model_state)

    logger.info("Loaded %d/%d parameters from %s%s",
                len(matched), len(model_state), weight_path,
                f" ({len(unused)} unused checkpoint keys)" if unused else "")

    return {"matched": sorted(matched), "missing": missing,
            "unused": unused, "shape_mismatched": shape_mismatched}


def _mismatch_message(weight_path, model, model_state, matched, missing,
                      shape_mismatched, unused) -> str:
    lines = [
        f"{weight_path} does not match {type(model).__name__}: "
        f"{len(matched)}/{len(model_state)} parameters matched.",
    ]

    if shape_mismatched:
        lines.append("")
        lines.append("Shape mismatches (model, checkpoint):")
        for key, (want, got) in sorted(shape_mismatched.items())[:8]:
            lines.append(f"    {key}: {want} vs {got}")
        if len(shape_mismatched) > 8:
            lines.append(f"    ... and {len(shape_mismatched) - 8} more")

    if missing:
        lines.append("")
        lines.append(f"Absent from the checkpoint ({len(missing)}):")
        for key in sorted(missing)[:8]:
            lines.append(f"    {key}  {tuple(model_state[key].shape)}")
        if len(missing) > 8:
            lines.append(f"    ... and {len(missing) - 8} more")

    if unused:
        lines.append("")
        lines.append(f"In the checkpoint but unused ({len(unused)}): {unused[:5]}")

    lines.append("")
    lines.append(
        "The architecture settings and the checkpoint disagree. Check "
        "feature_vector_size, num_layers_regressor and batch_norm against the values the "
        "model was trained with -- loading anyway would leave these parameters randomly "
        "initialised and produce confident, meaningless output."
    )
    return "\n".join(lines)
