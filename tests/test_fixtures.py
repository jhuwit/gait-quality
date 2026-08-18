"""Validate the committed fixture itself.

real_bout.npy is consumed heavily from Phase 1 onward (preprocessing and detection golden
comparisons). A fixture nothing loads is a fixture that can rot silently, so these tests
pin its contract now: the shape and units the models assume, and the fact that the
detection checkpoint actually finds walking in it.

The last test doubles as the end-to-end sanity check for the released detection model on
real data.
"""

import numpy as np
import pytest
import torch

from utils import get_config, setup_model

TARGET_FS = 30
WINDOW_LEN = 300     # 10 s
STEP_LEN = 30        # 1 s


def test_shape_and_dtype(real_bout):
    assert real_bout.ndim == 2 and real_bout.shape[1] == 3
    assert real_bout.dtype == np.float32
    assert len(real_bout) > WINDOW_LEN, "fixture must be longer than one window"


def test_no_missing_samples(real_bout):
    assert np.isfinite(real_bout).all(), "fixture contains NaN or inf"


def test_units_are_g(real_bout):
    """The models take gravity-calibrated acceleration in g, not m/s^2.

    A wrist recording averages close to 1 g. If someone regenerates this fixture from a
    source in m/s^2 the magnitude jumps ~9.8x and every downstream metric silently
    degrades -- the single most common way to get plausible but wrong predictions.
    """
    median_magnitude = float(np.median(np.linalg.norm(real_bout, axis=1)))
    assert 0.5 < median_magnitude < 2.0, (
        f"median magnitude {median_magnitude:.3f} is not consistent with units of g "
        f"(expected ~1.0; m/s^2 data would sit near 9.8)."
    )


def test_duration_is_about_27_minutes(real_bout):
    minutes = len(real_bout) / TARGET_FS / 60
    assert 25 < minutes < 30, f"expected ~27 min at {TARGET_FS} Hz, got {minutes:.2f}"


def test_detection_finds_walking_in_the_real_bout(real_bout, rush_cfg):
    """The fixture is one continuous reference walking bout, so nearly all of it is gait.

    This is the end-to-end check on the released 128-d detection checkpoint: measured
    26.98 of 27.13 minutes (99.4% of windows) at the time of writing. The bound is loose
    because it guards against the model or preprocessing breaking, not against small
    changes in sensitivity.
    """
    c = get_config(rush_cfg, model_type="gait_detection")
    model = setup_model(
        net=c.net, head=c.head, eldernet_linear_output=c.feature_vector_size,
        epoch_len=rush_cfg.dataloader.epoch_len, is_classification=True,
        output_size=c.output_size, pretrained=c.pretrained,
        trained_model_path=c.trained_model_path, device="cpu",
    ).eval()

    starts = range(0, len(real_bout) - WINDOW_LEN + 1, STEP_LEN)
    windows = np.stack([real_bout[i:i + WINDOW_LEN] for i in starts])
    x = torch.tensor(np.transpose(windows, (0, 2, 1)), dtype=torch.float32)

    preds = []
    with torch.no_grad():
        for i in range(0, len(x), 512):
            preds.append(model(x[i:i + 512]).argmax(1))
    fraction_gait = float(torch.cat(preds).float().mean())

    assert fraction_gait > 0.90, (
        f"only {fraction_gait:.1%} of windows in a known continuous walking bout were "
        f"classified as gait (expected >90%). Detection checkpoint, its architecture "
        f"config, or the fixture units may be wrong."
    )
