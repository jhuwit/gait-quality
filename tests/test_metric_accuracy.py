"""Catch scale errors in the regression heads.

Every regression head ends in ``max_mu * sigmoid(x)``, so ``max_mu`` is a hard multiplier
on every prediction and must equal the value used at training time. It lives in config,
not in the checkpoint, and nothing validates the two against each other -- which is how
two wrong values shipped:

    cadence     max_mu 160 instead of 150   MAE 2.84 -> 7.15 steps/min
    step_count  max_mu 30  instead of 25    MAE 0.92 -> 2.74 steps/10s

Correlation cannot catch this: Pearson r is scale-invariant, so r is identical either way
(0.831 for step_count under both). Only absolute error moves. Hence MAE.

Thresholds are 2x the measured MAE. That margin makes these scale-error detectors, not
performance benchmarks -- a real regression in model quality is not what they are for, and
they should not be tightened into a benchmark without a plan for maintaining them.

Measured 2026-08-18 on 500 windows of the Mobilise-D TVS test set, sampled with
default_rng(42), against the released checkpoints:

    model        max_mu       MAE   threshold   checkpoint md5 (first 12)
    gait_speed      2.0    0.0755       0.151   4e996e9faf12
    cadence         150    2.8391       5.678   94d7577cb96c
    gait_length     2.0    0.0894       0.179   ffd75cd676b8
    regularity      1.0    0.0814       0.163   e89dd6829145
    step_count       25    0.9163       1.833   67dd3051005b

Needs the parsed Mobilise-D dataset; skips without it.
"""

import numpy as np
import pytest
import torch

from utils import get_config, setup_model

SAMPLE_SIZE = 500
SAMPLE_SEED = 42

# model -> (label key, MAE threshold, unit)
EXPECTATIONS = {
    "gait_speed":  ("gait_speed",  0.151, "m/s"),
    "cadence":     ("cadence",     5.678, "steps/min"),
    "gait_length": ("gait_length", 0.179, "m"),
    "regularity":  ("regularity",  0.163, "unitless"),
    "step_count":  ("step_count",  1.833, "steps/10s"),
}


def _predict(model, x, batch=256):
    out = []
    with torch.no_grad():
        for i in range(0, len(x), batch):
            out.append(model(x[i:i + batch]))
    return torch.cat(out)[:, 0].numpy()


@pytest.fixture(scope="module")
def sample(tvs_test_windows):
    """A fixed 500-window subset plus its reference labels."""
    acc, labels, _subjects = tvs_test_windows
    if len(acc) < SAMPLE_SIZE:
        pytest.skip(
            f"Test set has {len(acc)} windows, fewer than the {SAMPLE_SIZE} these "
            f"thresholds were measured on; the comparison would not be meaningful."
        )
    idx = np.random.default_rng(SAMPLE_SEED).choice(len(acc), SAMPLE_SIZE, replace=False)
    x = torch.tensor(acc[idx], dtype=torch.float32)

    ref = {k: v[idx] for k, v in labels.items()}
    # No step-count labels exist; a 10-second window contains cadence/6 steps by definition.
    ref["step_count"] = ref["cadence"] / 6.0
    return x, ref


def _mae(rush_cfg, sample, name, max_mu=None):
    x, ref = sample
    c = get_config(rush_cfg, model_type=name)
    model = setup_model(
        net=c.net, head=c.head, eldernet_linear_output=c.feature_vector_size,
        epoch_len=rush_cfg.dataloader.epoch_len, is_regression=True,
        max_mu=c.max_mu if max_mu is None else max_mu,
        num_layers_regressor=c.num_layers_regressor, batch_norm=c.batch_norm,
        pretrained=True, trained_model_path=c.trained_model_path, device="cpu",
    ).eval()

    target = ref[EXPECTATIONS[name][0]]
    ok = np.isfinite(target)
    return float(np.abs(_predict(model, x)[ok] - target[ok]).mean())


@pytest.mark.parametrize("name", list(EXPECTATIONS))
def test_metric_mae_within_threshold(rush_cfg, sample, name):
    _label, threshold, unit = EXPECTATIONS[name]
    mae = _mae(rush_cfg, sample, name)
    assert mae < threshold, (
        f"{name}: MAE {mae:.4f} {unit} exceeds {threshold} -- most likely max_mu in "
        f"conf/config_rush.yaml no longer matches the checkpoint."
    )


@pytest.mark.parametrize("name,wrong_max_mu", [("cadence", 160), ("step_count", 30)])
def test_historical_max_mu_errors_would_fail(rush_cfg, sample, name, wrong_max_mu):
    """The two values that actually shipped must break these tests.

    Without this, the thresholds above could drift loose enough to stop catching the very
    class of error they exist for.
    """
    threshold = EXPECTATIONS[name][1]
    mae = _mae(rush_cfg, sample, name, max_mu=wrong_max_mu)
    assert mae > threshold, (
        f"{name} with the historical wrong max_mu={wrong_max_mu} gives MAE {mae:.4f}, "
        f"which is still under the {threshold} threshold. The threshold is too loose to "
        f"catch a scale error and must be tightened."
    )
