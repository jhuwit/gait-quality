"""Estimate gait quality on detected walking bouts.

Four independently trained ElderNet regressors -- speed, cadence, stride length,
regularity -- plus step count, run per 10-second window. Two cross-checks come along for
free and are worth keeping:

``stride_length_indirect_m`` re-derives stride length as ``120 * speed / cadence`` from
two other heads. Agreement between it and the direct estimate is evidence that three
independently trained models are behaving consistently.

``regularity_signal_processing`` is the classical autocorrelation estimate from
regularity.py. ElderNet's regularity model was trained against the *lower-back* version of
that measure, so the two are related but not interchangeable at the wrist. Comparing them
is a sanity check, not a ground truth.

Windows are re-cut inside each bout so that none straddles a bout boundary, and the
regressors only ever see windows inside a detected bout. Run on non-walking data they
return confident, meaningless numbers.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from gait_quality.detection import run_batch

logger = logging.getLogger(__name__)

# Model name -> output column. step_count is included when its checkpoint is configured.
QUALITY_MODELS = {
    "gait_speed": "gait_speed_m_s",
    "cadence": "cadence_steps_min",
    "gait_length": "stride_length_m",
    "regularity": "regularity_eldernet",
}


def windows_within_bouts(acc: np.ndarray, bouts, window_len: int, step_len: int):
    """Windows cut inside bout boundaries.

    Returns (windows (M, window_len, 3), bout_ids (M,), start_samples (M,)). A bout
    shorter than one window contributes nothing.
    """
    if step_len <= 0:
        raise ValueError(f"step_len must be positive, got {step_len}")

    windows, bout_ids, starts = [], [], []

    for bout in bouts:
        begin, end = bout["start_sample"], min(bout["end_sample"], len(acc))
        segment = acc[begin:end]
        for offset in range(0, len(segment) - window_len + 1, step_len):
            windows.append(segment[offset:offset + window_len])
            bout_ids.append(bout["bout_id"])
            starts.append(begin + offset)

    if not windows:
        return (np.empty((0, window_len, 3)), np.array([], dtype=int),
                np.array([], dtype=int))

    return np.stack(windows), np.array(bout_ids), np.array(starts)


def estimate_quality(acc: np.ndarray, bouts, models: dict, cfg, device="cpu",
                     index=None) -> pd.DataFrame:
    """Per-window gait quality for every detected bout.

    Args:
        acc: Preprocessed signal, (N, 3) at ``cfg.resampled_hz``.
        bouts: Bout dicts from detection.detect_bouts.
        models: name -> model, covering QUALITY_MODELS and optionally 'step_count'.
        cfg: The ``pipeline`` config block.
        device: Torch device.
        index: Optional DatetimeIndex over ``acc``, used to timestamp each window.

    Returns:
        One row per window, empty (with the right columns) when no bout is long enough.
    """
    from gait_quality.detection import _as_config
    cfg = _as_config(cfg)

    target_fs = cfg["resampled_hz"]
    window_sec = cfg["window_sec"]
    window_len = int(target_fs * window_sec)
    step_len = int(target_fs * (window_sec - cfg["window_overlap_sec"]))

    batch_size = cfg.get("inference_batch_size", 512)
    if not isinstance(batch_size, (int, np.integer)) or batch_size <= 0:
        raise ValueError(f"inference_batch_size must be a positive integer, "
                         f"got {batch_size!r}")

    windows, bout_ids, starts = windows_within_bouts(acc, bouts, window_len, step_len)

    columns = (["bout_id", "start_sample"] + list(QUALITY_MODELS.values())
               + ["step_count", "stride_length_indirect_m", "regularity_signal_processing"])
    if len(windows) == 0:
        logger.warning("No bout is long enough for a %d s window; nothing to estimate",
                       window_sec)
        return pd.DataFrame(columns=(["timestamp"] if index is not None else []) + columns)

    frame = pd.DataFrame({"bout_id": bout_ids, "start_sample": starts})
    if index is not None:
        frame.insert(0, "timestamp", [index[i] for i in starts])

    # A model may legitimately be absent -- a checkpoint that was not shipped, or one the
    # caller chose not to load. Its column is NaN rather than a KeyError, so one missing
    # metric does not cost the other four.
    for name, column in list(QUALITY_MODELS.items()) + [("step_count", "step_count")]:
        if name in models:
            frame[column] = _predict(models[name], windows, device, batch_size)
        else:
            logger.warning("No %s model supplied; %s will be blank.", name, column)
            frame[column] = np.nan

    # 120 * speed / cadence: metres per stride, from two independently trained heads.
    # NaN when either head is missing, since the comparison against 0 is False for NaN.
    with np.errstate(divide="ignore", invalid="ignore"):
        frame["stride_length_indirect_m"] = np.where(
            frame["cadence_steps_min"] > 0,
            120.0 * frame["gait_speed_m_s"] / frame["cadence_steps_min"],
            np.nan,
        )

    frame["regularity_signal_processing"] = signal_processing_regularity(windows, target_fs)

    # summarise_bouts needs both to turn window counts into seconds.
    frame.attrs["window_sec"] = window_sec
    frame.attrs["stride_sec"] = window_sec - cfg["window_overlap_sec"]
    return frame


def _predict(model, windows: np.ndarray, device, batch_size: int) -> np.ndarray:
    return np.concatenate([
        run_batch(windows[i:i + batch_size], model, device)
        for i in range(0, len(windows), batch_size)
    ])


def signal_processing_regularity(windows: np.ndarray, fs: int) -> np.ndarray:
    """Autocorrelation-based stride regularity on the acceleration magnitude."""
    from regularity import calc_regularity

    return np.array([
        calc_regularity(np.linalg.norm(window, axis=1), fs) for window in windows
    ])


def summarise_bouts(windows_df: pd.DataFrame, window_sec: int = None,
                    stride_sec: float = None) -> pd.DataFrame:
    """One row per bout: the median of each metric across its windows.

    Per-window predictions are noisy; the bout is the unit of analysis.

    W windows of ``window_sec`` seconds spaced ``stride_sec`` apart span
    ``(W - 1) * stride_sec + window_sec`` seconds. Both default to the values
    estimate_quality records on the frame; hardcoding the ``+ 9`` that the default
    10-second window with 9-second overlap happens to produce would silently give wrong
    durations for any other windowing.
    """
    if window_sec is None:
        window_sec = windows_df.attrs.get("window_sec", 10)
    if stride_sec is None:
        stride_sec = windows_df.attrs.get("stride_sec", 1)
    if windows_df.empty:
        return pd.DataFrame(columns=["bout_id", "n_windows", "duration_sec"])

    metrics = [c for c in windows_df.columns
               if c not in ("bout_id", "start_sample", "timestamp")]

    aggregations = {"n_windows": ("bout_id", "size")}
    if "timestamp" in windows_df.columns:
        aggregations["start_time"] = ("timestamp", "min")
    aggregations.update({metric: (metric, "median") for metric in metrics})

    bouts = windows_df.groupby("bout_id").agg(**aggregations).reset_index()

    bouts.insert(2, "duration_sec",
                 (bouts["n_windows"] - 1) * stride_sec + window_sec)
    return bouts


def summarise_recording(windows_df: pd.DataFrame, second_labels: np.ndarray) -> dict:
    """Recording-level summary: walking time, bout count, and per-metric percentiles."""
    summary = {
        "walking_time_min": float(np.sum(second_labels)) / 60.0,
        "n_bouts": int(windows_df["bout_id"].nunique()) if not windows_df.empty else 0,
        "n_walking_windows": int(len(windows_df)),
    }

    metrics = [c for c in windows_df.columns
               if c not in ("bout_id", "start_sample", "timestamp")]
    for metric in metrics:
        values = pd.to_numeric(windows_df[metric], errors="coerce").to_numpy(dtype=float)
        values = values[np.isfinite(values)]
        if len(values) == 0:
            summary[f"{metric}_median"] = np.nan
            summary[f"{metric}_p10"] = np.nan
            summary[f"{metric}_p90"] = np.nan
        else:
            summary[f"{metric}_median"] = float(np.median(values))
            summary[f"{metric}_p10"] = float(np.percentile(values, 10))
            summary[f"{metric}_p90"] = float(np.percentile(values, 90))

    return summary
