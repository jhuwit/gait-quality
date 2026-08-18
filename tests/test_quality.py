"""Gait quality estimation on detected bouts."""

import numpy as np
import pandas as pd
import pytest

from gait_quality import detection, quality
from gait_quality.config import load_config
from gait_quality.weights import build_model

TARGET_FS = 30
WINDOW_LEN = 300
STEP_LEN = 30


@pytest.fixture(scope="module")
def cfg():
    return load_config()


@pytest.fixture(scope="module")
def models(cfg):
    names = list(quality.QUALITY_MODELS) + ["step_count"]
    return {name: build_model(cfg.models[name], epoch_len=cfg.pipeline.epoch_len)
            for name in names}


# ------------------------------------------------------------------ windowing

def test_windows_never_straddle_a_bout_boundary():
    acc = np.arange(6000 * 3, dtype=float).reshape(6000, 3)
    bouts = [
        {"bout_id": 1, "start_sample": 0, "end_sample": 900},
        {"bout_id": 2, "start_sample": 3000, "end_sample": 4200},
    ]
    windows, bout_ids, starts = quality.windows_within_bouts(acc, bouts, WINDOW_LEN, STEP_LEN)

    for bout_id, start in zip(bout_ids, starts):
        bout = next(b for b in bouts if b["bout_id"] == bout_id)
        assert start >= bout["start_sample"]
        assert start + WINDOW_LEN <= bout["end_sample"]


def test_bout_shorter_than_a_window_contributes_nothing():
    acc = np.zeros((6000, 3))
    bouts = [{"bout_id": 1, "start_sample": 0, "end_sample": 200}]     # < 300 samples
    windows, _, _ = quality.windows_within_bouts(acc, bouts, WINDOW_LEN, STEP_LEN)
    assert len(windows) == 0


def test_bout_end_beyond_the_signal_is_clipped():
    acc = np.zeros((500, 3))
    bouts = [{"bout_id": 1, "start_sample": 0, "end_sample": 10_000}]
    _, _, starts = quality.windows_within_bouts(acc, bouts, WINDOW_LEN, STEP_LEN)
    assert all(start + WINDOW_LEN <= len(acc) for start in starts)


def test_window_count_matches_bout_length():
    acc = np.zeros((6000, 3))
    bouts = [{"bout_id": 1, "start_sample": 0, "end_sample": 900}]     # 900 samples
    windows, _, _ = quality.windows_within_bouts(acc, bouts, WINDOW_LEN, STEP_LEN)
    assert len(windows) == (900 - 300) // 30 + 1


# ------------------------------------------------------------------ estimation

@pytest.fixture(scope="module")
def estimated(real_bout, models, cfg):
    merged, bouts = detection.find_bouts(real_bout, models_gait(cfg), "cpu", cfg.pipeline)
    index = pd.date_range("2026-03-01 09:00:00", periods=len(real_bout),
                          freq=pd.Timedelta(seconds=1) / TARGET_FS)
    frame = quality.estimate_quality(real_bout, bouts, models, cfg.pipeline,
                                     device="cpu", index=index)
    return frame, merged, bouts


def models_gait(cfg):
    return build_model(cfg.models.gait_detection, epoch_len=cfg.pipeline.epoch_len)


def test_metrics_are_in_physically_plausible_ranges(estimated):
    """Real walking from an older adult with Parkinson's -- not a performance benchmark,
    just a check that nothing is scaled wrongly."""
    frame, _, _ = estimated
    assert len(frame) > 1000

    assert 0.3 < frame["gait_speed_m_s"].median() < 1.8
    assert 60 < frame["cadence_steps_min"].median() < 130
    assert 0.5 < frame["stride_length_m"].median() < 1.8
    assert 0.0 <= frame["regularity_eldernet"].median() <= 1.0
    assert 5 < frame["step_count"].median() < 25       # steps per 10 s window


def test_direct_and_indirect_stride_length_agree(estimated):
    """120*speed/cadence uses two other heads; agreement is evidence the chain is sane."""
    frame, _, _ = estimated
    direct = frame["stride_length_m"].median()
    indirect = frame["stride_length_indirect_m"].median()
    assert abs(direct - indirect) < 0.25, (
        f"direct {direct:.3f} m vs indirect {indirect:.3f} m -- the speed, cadence and "
        f"stride-length heads disagree more than expected"
    )


def test_step_count_is_consistent_with_cadence(estimated):
    """A 10-second window contains cadence/6 steps by definition."""
    frame, _, _ = estimated
    implied = frame["cadence_steps_min"] / 6.0
    assert np.abs(frame["step_count"] - implied).median() < 2.0


def test_every_window_belongs_to_a_detected_bout(estimated):
    frame, _, bouts = estimated
    assert set(frame["bout_id"]) <= {b["bout_id"] for b in bouts}


def test_timestamps_are_attached_and_ordered(estimated):
    frame, _, _ = estimated
    assert "timestamp" in frame.columns
    assert frame["timestamp"].is_monotonic_increasing


def test_signal_processing_regularity_is_bounded(estimated):
    frame, _, _ = estimated
    values = frame["regularity_signal_processing"].dropna()
    assert len(values) > 0
    assert values.between(-1.0, 1.0).all()


# ------------------------------------------------------------------ empty cases

def test_no_bouts_yields_an_empty_frame_with_the_right_columns(models, cfg):
    frame = quality.estimate_quality(np.zeros((6000, 3)), [], models, cfg.pipeline)
    assert frame.empty
    for column in quality.QUALITY_MODELS.values():
        assert column in frame.columns


def test_summaries_of_an_empty_frame_do_not_raise(models, cfg):
    frame = quality.estimate_quality(np.zeros((6000, 3)), [], models, cfg.pipeline)
    assert quality.summarise_bouts(frame).empty

    summary = quality.summarise_recording(frame, np.zeros(100, dtype=int))
    assert summary["n_bouts"] == 0
    assert summary["walking_time_min"] == 0.0


# ------------------------------------------------------------------ aggregation

def test_bout_summary_shape_and_duration(estimated):
    frame, _, bouts = estimated
    summary = quality.summarise_bouts(frame)

    assert len(summary) == frame["bout_id"].nunique()
    assert (summary["duration_sec"] == summary["n_windows"] + 9).all()
    assert "gait_speed_m_s" in summary.columns


def test_recording_summary_reports_walking_time(estimated):
    frame, merged, _ = estimated
    summary = quality.summarise_recording(frame, merged)

    assert summary["walking_time_min"] == pytest.approx(merged.sum() / 60)
    assert summary["n_walking_windows"] == len(frame)
    assert summary["gait_speed_m_s_p10"] <= summary["gait_speed_m_s_median"]
    assert summary["gait_speed_m_s_median"] <= summary["gait_speed_m_s_p90"]


def test_summary_handles_all_nan_metrics():
    frame = pd.DataFrame({"bout_id": [1, 1], "start_sample": [0, 30],
                          "gait_speed_m_s": [np.nan, np.nan]})
    summary = quality.summarise_recording(frame, np.ones(60, dtype=int))
    assert np.isnan(summary["gait_speed_m_s_median"])


# ------------------------------------------------------------------ regressions

def test_bout_duration_follows_window_length_rather_than_a_hardcoded_9():
    """A bout of W windows spans W + window_sec - 1 seconds, whatever window_sec is."""
    frame = pd.DataFrame({"bout_id": [1] * 5, "start_sample": range(5),
                          "gait_speed_m_s": [1.0] * 5})

    assert quality.summarise_bouts(frame, window_sec=10)["duration_sec"].iloc[0] == 14
    assert quality.summarise_bouts(frame, window_sec=5)["duration_sec"].iloc[0] == 9
    assert quality.summarise_bouts(frame, window_sec=30)["duration_sec"].iloc[0] == 34


def test_window_length_is_carried_on_the_frame(estimated):
    frame, _, _ = estimated
    assert frame.attrs["window_sec"] == 10
    assert (quality.summarise_bouts(frame)["duration_sec"]
            == quality.summarise_bouts(frame, window_sec=10)["duration_sec"]).all()


def test_plain_dict_config_is_accepted(models, cfg):
    """Callers must not be forced to construct our Config type."""
    plain = {k: v for k, v in cfg.pipeline.items()}
    frame = quality.estimate_quality(np.zeros((6000, 3)), [], models, plain)
    assert frame.empty


def test_bad_batch_size_is_rejected(models, cfg):
    plain = dict(cfg.pipeline)
    plain["inference_batch_size"] = 0
    with pytest.raises(ValueError, match="positive integer"):
        quality.estimate_quality(np.zeros((6000, 3)),
                                 [{"bout_id": 1, "start_sample": 0, "end_sample": 3000}],
                                 models, plain)


def test_duration_accounts_for_the_window_stride():
    """W windows at stride S spanning L seconds cover (W-1)*S + L, not W + L - 1."""
    frame = pd.DataFrame({"bout_id": [1] * 5, "start_sample": range(5),
                          "gait_speed_m_s": [1.0] * 5})

    # default windowing: 10 s windows, 1 s stride -> 4*1 + 10 = 14
    assert quality.summarise_bouts(frame, window_sec=10, stride_sec=1)["duration_sec"].iloc[0] == 14
    # no overlap: 5 windows of 10 s back to back -> 4*10 + 10 = 50
    assert quality.summarise_bouts(frame, window_sec=10, stride_sec=10)["duration_sec"].iloc[0] == 50
    # 5 s overlap -> stride 5 -> 4*5 + 10 = 30
    assert quality.summarise_bouts(frame, window_sec=10, stride_sec=5)["duration_sec"].iloc[0] == 30


def test_stride_is_carried_on_the_frame(estimated):
    frame, _, _ = estimated
    assert frame.attrs["stride_sec"] == 1


def test_overlap_not_smaller_than_the_window_is_rejected(models, cfg):
    plain = dict(cfg.pipeline)
    plain["window_overlap_sec"] = plain["window_sec"]        # stride would be 0
    with pytest.raises(ValueError, match="step_len must be positive"):
        detection.make_windows(np.zeros((6000, 3)), 300, 0)

    with pytest.raises(ValueError, match="step_len must be positive"):
        quality.windows_within_bouts(
            np.zeros((6000, 3)),
            [{"bout_id": 1, "start_sample": 0, "end_sample": 3000}], 300, 0)


def test_a_missing_model_blanks_only_its_own_column(models, cfg, real_bout):
    """load_models() skips checkpoints that are absent; that must not cost the rest.

    Previously estimate_quality indexed models[name] unconditionally, so one missing
    optional checkpoint raised KeyError and no metric at all was produced.
    """
    partial = {k: v for k, v in models.items() if k != "regularity"}
    bouts = [{"bout_id": 1, "start_sample": 0, "end_sample": 3000}]

    frame = quality.estimate_quality(real_bout, bouts, partial, cfg.pipeline, device="cpu")

    assert frame["regularity_eldernet"].isna().all()
    assert frame["gait_speed_m_s"].notna().all()
    assert frame["cadence_steps_min"].notna().all()
    assert frame["stride_length_indirect_m"].notna().all()


def test_missing_speed_model_blanks_the_indirect_stride_length(models, cfg, real_bout):
    partial = {k: v for k, v in models.items() if k != "gait_speed"}
    bouts = [{"bout_id": 1, "start_sample": 0, "end_sample": 3000}]

    frame = quality.estimate_quality(real_bout, bouts, partial, cfg.pipeline, device="cpu")
    assert frame["gait_speed_m_s"].isna().all()
    assert frame["stride_length_indirect_m"].isna().all()
    assert frame["stride_length_m"].notna().all()
