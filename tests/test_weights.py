"""The strict loader must refuse what utils.load_weights accepted silently.

These run everywhere: weights/ is committed, so a missing checkpoint is a real failure.
"""

import numpy as np
import pytest
import torch

from gait_quality.config import load_config
from gait_quality.weights import build_model, load_weights

ALL_MODELS = ["gait_detection", "step_count", "gait_speed",
              "cadence", "gait_length", "regularity"]


@pytest.fixture(scope="module")
def cfg():
    return load_config()


@pytest.mark.parametrize("name", ALL_MODELS)
def test_every_released_checkpoint_loads_cleanly(cfg, name):
    model = build_model(cfg.models[name], epoch_len=cfg.pipeline.epoch_len)
    assert not model.training, "build_model must return a model in eval mode"


@pytest.mark.parametrize("name", ALL_MODELS)
def test_loaded_model_produces_finite_output(cfg, name):
    model = build_model(cfg.models[name], epoch_len=cfg.pipeline.epoch_len)
    x = torch.zeros(2, 3, 300)
    with torch.no_grad():
        out = model(x)
    assert torch.isfinite(out).all()


def test_wrong_feature_vector_size_raises(cfg):
    """The 50-vs-128 detection error: shapes clash, so this must not load."""
    block = dict(cfg.models.gait_detection)
    block["feature_vector_size"] = 50

    with pytest.raises(RuntimeError) as excinfo:
        build_model(block, epoch_len=cfg.pipeline.epoch_len)

    message = str(excinfo.value)
    assert "Shape mismatches" in message
    assert "fc.linear3.weight" in message
    assert "feature_vector_size" in message


def test_wrong_num_layers_regressor_raises(cfg):
    """Adding a regressor layer the checkpoint never had leaves it randomly initialised.

    This is the silent case: no shape clashes, the extra layer simply is not in the file.
    utils.load_weights would report a count and carry on.
    """
    block = dict(cfg.models.gait_speed)
    block["num_layers_regressor"] = 2       # released checkpoint has 0

    with pytest.raises(RuntimeError) as excinfo:
        build_model(block, epoch_len=cfg.pipeline.epoch_len)
    assert "Absent from the checkpoint" in str(excinfo.value)


def test_wrong_batch_norm_raises(cfg):
    """batch_norm=True adds bn_layers the checkpoint lacks."""
    block = dict(cfg.models.regularity)
    assert block["batch_norm"] is False
    block["batch_norm"] = True

    with pytest.raises(RuntimeError) as excinfo:
        build_model(block, epoch_len=cfg.pipeline.epoch_len)
    assert "bn_layers" in str(excinfo.value)


def test_error_names_the_offending_checkpoint(cfg):
    block = dict(cfg.models.gait_detection)
    block["feature_vector_size"] = 50
    with pytest.raises(RuntimeError, match="gait_detection_weights"):
        build_model(block, epoch_len=cfg.pipeline.epoch_len)


def test_num_batches_tracked_is_not_required(cfg, tmp_path):
    """That buffer is optional -- its absence must not be treated as a mismatch."""
    block = dict(cfg.models.cadence)
    model = build_model(block, epoch_len=cfg.pipeline.epoch_len)

    stripped = {k: v for k, v in torch.load(block["trained_model_path"],
                                            map_location="cpu").items()
                if not k.endswith("num_batches_tracked")}
    path = tmp_path / "stripped.pt"
    torch.save(stripped, path)

    report = load_weights(path, model, device="cpu")
    assert report["missing"] == []


def test_report_lists_unused_checkpoint_keys(cfg):
    """The released regressors carry an unused uncertainty head; that is expected."""
    block = cfg.models.cadence
    model = build_model(block, epoch_len=cfg.pipeline.epoch_len)
    report = load_weights(block.trained_model_path, model, device="cpu")
    assert any(k.startswith("regressor.var") for k in report["unused"])


def test_non_state_dict_checkpoint_is_rejected(cfg, tmp_path):
    path = tmp_path / "not_a_state_dict.pt"
    torch.save([1, 2, 3], path)

    model = build_model(cfg.models.cadence, epoch_len=cfg.pipeline.epoch_len)
    with pytest.raises(RuntimeError, match="does not contain a state dict"):
        load_weights(path, model, device="cpu")


def test_max_mu_scales_the_output(cfg):
    """Direct evidence that max_mu is a hard multiplier, not a hint.

    This is why a wrong max_mu shifts every prediction while leaving correlation intact.
    """
    block = dict(cfg.models.cadence)
    x = torch.zeros(4, 3, 300)

    block["max_mu"] = 150
    with torch.no_grad():
        at_150 = build_model(block, epoch_len=cfg.pipeline.epoch_len)(x)

    block["max_mu"] = 160
    with torch.no_grad():
        at_160 = build_model(block, epoch_len=cfg.pipeline.epoch_len)(x)

    np.testing.assert_allclose(at_160.numpy(), at_150.numpy() * (160 / 150), rtol=1e-5)
