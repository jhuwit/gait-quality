"""Every model in conf/config_rush.yaml must match its checkpoint exactly.

utils.load_weights keeps only the checkpoint keys that match the model it was handed and
leaves everything else at its random initialisation, printing a count. A wrong
architecture setting therefore yields *predictions*, not an error. These tests turn that
silent failure into a loud one.

They do not skip: weights/ is committed, so a missing checkpoint is a real failure.
"""

import torch
import pytest

from utils import get_config, setup_model

MODEL_NAMES = ["gait_detection", "step_count", "gait_speed",
               "cadence", "gait_length", "regularity"]


def build(cfg, name, device="cpu"):
    """Build a model exactly as RUSH/rush_pipeline.py main() does."""
    c = get_config(cfg, model_type=name)
    kwargs = dict(
        net=c.net,
        head=c.head if c.net == "ElderNet" else None,
        eldernet_linear_output=c.feature_vector_size if c.net == "ElderNet" else None,
        epoch_len=cfg.dataloader.epoch_len,
        pretrained=c.pretrained,
        trained_model_path=c.trained_model_path,
        device=device,
    )
    if name == "gait_detection":
        kwargs.update(is_classification=True, output_size=c.output_size)
    else:
        kwargs.update(
            is_regression=c.is_regression,
            max_mu=c.max_mu,
            num_layers_regressor=c.num_layers_regressor,
            batch_norm=c.batch_norm,
        )
    return setup_model(**kwargs), c


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_checkpoint_exists(rush_cfg, repo_root, name):
    c = get_config(rush_cfg, model_type=name)
    path = repo_root / c.trained_model_path
    assert path.exists(), (
        f"{name}: checkpoint missing at {c.trained_model_path}. "
        "RUSH/rush_pipeline.py loads every model at startup and will fail without it."
    )


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_every_parameter_is_in_the_checkpoint(rush_cfg, name):
    """No model parameter may be left at its random initialisation."""
    model, c = build(rush_cfg, name)
    ckpt = torch.load(c.trained_model_path, map_location="cpu")

    missing = [k for k in model.state_dict() if k not in ckpt]
    assert not missing, (
        f"{name}: {len(missing)} parameters absent from {c.trained_model_path} and left "
        f"randomly initialised, e.g. {missing[:5]}. Check feature_vector_size / "
        f"num_layers_regressor / batch_norm against the checkpoint."
    )


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_checkpoint_shapes_match(rush_cfg, name):
    """A key can be present but the wrong shape -- that must not load silently."""
    model, c = build(rush_cfg, name)
    ckpt = torch.load(c.trained_model_path, map_location="cpu")

    mismatched = {
        k: (tuple(v.shape), tuple(ckpt[k].shape))
        for k, v in model.state_dict().items()
        if k in ckpt and hasattr(ckpt[k], "shape") and v.shape != ckpt[k].shape
    }
    assert not mismatched, f"{name}: shape mismatches (model, checkpoint): {mismatched}"


def test_wrong_feature_vector_size_is_detected(rush_cfg):
    """Guard on the guard: the 50-vs-128 error must be caught, not absorbed.

    The released gait_detection checkpoint has a 128-d embedding. Building the 50-d
    variant it replaced must fail loudly rather than quietly loading a partial model.
    """
    c = get_config(rush_cfg, model_type="gait_detection")
    with pytest.raises(RuntimeError):
        setup_model(
            net=c.net, head=c.head,
            eldernet_linear_output=50,          # the old, wrong size
            epoch_len=rush_cfg.dataloader.epoch_len,
            is_classification=True, output_size=c.output_size,
            pretrained=c.pretrained, trained_model_path=c.trained_model_path,
            device="cpu",
        )
