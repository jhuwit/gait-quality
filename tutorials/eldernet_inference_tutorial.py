"""
ElderNet end-to-end inference tutorial
======================================

Raw wrist accelerometer  ->  gait detection  ->  walking bouts  ->  gait quality metrics.

This script is a *teaching* version of ``RUSH/rush_pipeline.py``. The RUSH pipeline is
tied to the RUSH MAP file layout (Axivity / GENEActiv ``.mat`` files, Hydra configs,
day-level aggregation over week-long recordings). This tutorial does the same five
inference steps on a plain ``(N, 3)`` acceleration array, so you can run it on any IMU
you have -- including before you have access to RUSH MAP.

Run it end to end without any data::

    python tutorials/eldernet_inference_tutorial.py --demo

Run it on your own recording (N x 3 array, in units of *g*, any sampling rate)::

    python tutorials/eldernet_inference_tutorial.py \
        --input my_wrist_acc.npy --fs 100 --start-time "2026-01-01 08:00:00"

    python tutorials/eldernet_inference_tutorial.py \
        --input my_wrist_acc.csv --fs 128 --use-actipy

Outputs (written to ``--outdir``, default ``tutorials/output/``):
    windows.csv  -- one row per 10-second walking window, with all four gait metrics
    bouts.csv    -- one row per walking bout (median across the bout's windows)
    summary.txt  -- recording-level summary

See ``tutorials/README.md`` for the conceptual walkthrough and for the list of
assumptions the released checkpoints make about your input.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import signal

# Make the repository root importable when this file is run from anywhere.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from regularity import calc_regularity  # noqa: E402
from utils import setup_model  # noqa: E402

# These helpers are imported rather than re-implemented so that this tutorial stays in
# sync with the pipeline used for the paper. Importing RUSH.rush_pipeline pulls in
# actipy / mat73; both are listed in requirements.txt.
try:
    from RUSH.rush_pipeline import (  # noqa: E402
        acc2df,
        calc_second_prediction,
        detect_bouts,
        merge_gait_bouts,
        process_batch,
    )
except ImportError as exc:  # pragma: no cover - dependency guidance only
    raise SystemExit(
        f"Could not import the RUSH pipeline helpers ({exc}).\n"
        "Install the project dependencies first:  pip install -r requirements.txt"
    )


# --------------------------------------------------------------------------------------
# 0. Constants -- these are fixed by how the released checkpoints were trained.
# --------------------------------------------------------------------------------------
TARGET_FS = 30                                  # Hz. All ElderNet models expect 30 Hz.
WINDOW_SEC = 10                                 # Each prediction covers a 10-second window.
WINDOW_OVERLAP_SEC = 9                          # Sliding step of 1 s -> one prediction/second.
WINDOW_LEN = TARGET_FS * WINDOW_SEC             # 300 samples.
WINDOW_STEP_LEN = WINDOW_LEN - TARGET_FS * WINDOW_OVERLAP_SEC   # 30 samples = 1 s.

MIN_BOUT_SEC = 10                               # Discard walking bouts shorter than this.
MERGE_GAP_SEC = 3                               # Merge bouts separated by a gap this short.
BATCH_SIZE = 512                                # Windows per forward pass.

# Architecture + output-scaling settings for each released checkpoint. These mirror
# conf/config_rush.yaml. `max_mu` MUST match the value the checkpoint was trained with:
# the regression head ends in `max_mu * sigmoid(x)`, so a wrong max_mu rescales every
# prediction (e.g. cadence with max_mu=160 instead of 150 inflates every value by 6.7%).
MODEL_SPECS = {
    "gait_detection": dict(
        weights="weights/gait_detection_weights.pt",
        feature_vector_size=128,
        is_classification=True,
        output_size=2,
    ),
    "gait_speed": dict(
        weights="weights/gait_speed_weights.pt",
        feature_vector_size=128,
        is_regression=True,
        max_mu=2.0,             # m/s
        num_layers_regressor=0,
        batch_norm=False,
    ),
    "cadence": dict(
        weights="weights/cadence_weights.pt",
        feature_vector_size=128,
        is_regression=True,
        max_mu=150,             # steps/min
        num_layers_regressor=1,
        batch_norm=True,
    ),
    "gait_length": dict(
        weights="weights/gait_length_weights.pt",
        feature_vector_size=128,
        is_regression=True,
        max_mu=2.0,             # m
        num_layers_regressor=1,
        batch_norm=True,
    ),
    "regularity": dict(
        weights="weights/regularity_weights.pt",
        feature_vector_size=128,
        is_regression=True,
        max_mu=1.0,             # unitless, 0-1
        num_layers_regressor=1,
        batch_norm=False,
    ),
}

QUALITY_MODELS = ["gait_speed", "cadence", "gait_length", "regularity"]


def log(step, message):
    print(f"[{step}] {message}", flush=True)


# --------------------------------------------------------------------------------------
# 1. Load acceleration
# --------------------------------------------------------------------------------------
def make_demo_signal(fs=50, minutes=10, seed=42):
    """Synthesise a wrist-like signal: three walking segments inside quiet periods.

    This exists so the tutorial runs before you have real data. It is a plumbing check,
    NOT a validation of the models -- do not read anything into the metrics it produces.
    """
    rng = np.random.default_rng(seed)
    n = int(fs * 60 * minutes)
    t = np.arange(n) / fs

    # Baseline: gravity on one axis plus low-amplitude sensor/limb noise.
    acc = rng.normal(0, 0.02, size=(n, 3))
    acc[:, 1] += 1.0

    # Three walking segments with a wrist-like arm swing: a stride component (~0.9 Hz)
    # and a step component (~1.8 Hz).
    for start_min, dur_s in [(1, 90), (4, 120), (7, 60)]:
        s = min(int(start_min * 60 * fs), n)
        e = min(s + int(dur_s * fs), n)
        if e <= s:  # segment falls outside a short recording
            continue
        seg_t = t[s:e]
        acc[s:e, 0] += 0.35 * np.sin(2 * np.pi * 0.9 * seg_t)
        acc[s:e, 1] += 0.25 * np.sin(2 * np.pi * 1.8 * seg_t + 0.4)
        acc[s:e, 2] += 0.20 * np.sin(2 * np.pi * 0.9 * seg_t + 1.1)
        acc[s:e] += rng.normal(0, 0.05, size=(e - s, 3))

    return acc.astype(np.float64), fs


def load_acceleration(path):
    """Load an (N, 3) acceleration array in units of *g* from .npy or .csv."""
    path = Path(path)
    if path.suffix == ".npy":
        acc = np.load(path)
    elif path.suffix in (".csv", ".txt"):
        df = pd.read_csv(path)
        cols = [c for c in ("x", "y", "z") if c in df.columns]
        if len(cols) != 3:
            cols = list(df.columns[:3])
        acc = df[cols].to_numpy()
    else:
        raise ValueError(
            f"Unsupported input format '{path.suffix}'. Use .npy or .csv, or adapt the "
            "device-specific readers in RUSH/rush_pipeline.py."
        )

    acc = np.asarray(acc, dtype=np.float64)
    if acc.ndim != 2:
        raise ValueError(f"Expected a 2-D array, got shape {acc.shape}")
    if acc.shape[1] != 3:
        if acc.shape[0] == 3:
            acc = acc.T
        else:
            raise ValueError(f"Expected an (N, 3) array, got shape {acc.shape}")
    return acc


# --------------------------------------------------------------------------------------
# 2. Preprocess: calibrate (optional) and resample to 30 Hz
# --------------------------------------------------------------------------------------
def preprocess(acc, fs, start_time, use_actipy):
    """Return acceleration resampled to 30 Hz plus a matching DatetimeIndex.

    With ``use_actipy=True`` this follows the RUSH pipeline exactly: gravity
    calibration, non-wear detection and resampling in one pass. That is the recommended
    path for real multi-day recordings. The plain-resample fallback keeps the tutorial
    runnable on short clips, where actipy's calibration has too little data to work with.
    """
    if use_actipy:
        from actipy.reader import process as actipy_process

        log(2, f"Calibrating + resampling {fs} Hz -> {TARGET_FS} Hz with actipy")
        df_raw = acc2df(str(start_time), fs, len(acc), acc)
        df_proc, _info = actipy_process(
            df_raw,
            sample_rate=fs,
            lowpass_hz=None,
            calibrate_gravity=True,
            detect_nonwear=True,
            resample_hz=TARGET_FS,
            verbose=False,
        )
        # actipy marks non-wear as NaN; drop those samples for this short tutorial.
        # RUSH/rush_pipeline.py instead imputes them (imputeMissing) before windowing.
        df_proc = df_proc[["x", "y", "z"]].dropna()
        return df_proc.to_numpy(), df_proc.index

    log(2, f"Resampling {fs} Hz -> {TARGET_FS} Hz (no calibration)")
    if fs != TARGET_FS:
        n_out = int(round(len(acc) * TARGET_FS / fs))
        acc = signal.resample(acc, n_out, axis=0)
    index = pd.date_range(
        start=pd.to_datetime(start_time),
        periods=len(acc),
        freq=pd.Timedelta(seconds=1) / TARGET_FS,
        name="time",
    )
    return acc, index


# --------------------------------------------------------------------------------------
# 3. Window the signal
# --------------------------------------------------------------------------------------
def make_windows(acc):
    """Slice into (M, 300, 3) windows: 10 s long, 9 s overlap -> one window per second."""
    starts = range(0, len(acc) - WINDOW_LEN + 1, WINDOW_STEP_LEN)
    if not len(starts):
        raise ValueError(
            f"Recording is too short: need at least {WINDOW_LEN} samples "
            f"({WINDOW_SEC} s at {TARGET_FS} Hz), got {len(acc)}."
        )
    windows = np.stack([acc[i:i + WINDOW_LEN] for i in starts])
    return windows, np.fromiter(starts, dtype=int)


# --------------------------------------------------------------------------------------
# 4. Load the models
# --------------------------------------------------------------------------------------
def build_model(name, device):
    """Build one ElderNet model and load its checkpoint, verifying nothing is missing."""
    spec = MODEL_SPECS[name]
    weights_path = REPO_ROOT / spec["weights"]
    if not weights_path.exists():
        raise FileNotFoundError(
            f"Missing checkpoint for '{name}': {weights_path}\n"
            "The released weights live in weights/ -- see README.md."
        )

    model = setup_model(
        net="ElderNet",
        head="fc",
        eldernet_linear_output=spec["feature_vector_size"],
        epoch_len=WINDOW_SEC,
        is_classification=spec.get("is_classification", False),
        is_regression=spec.get("is_regression", False),
        output_size=spec.get("output_size", 1),
        max_mu=spec.get("max_mu"),
        num_layers_regressor=spec.get("num_layers_regressor"),
        batch_norm=spec.get("batch_norm", False),
        pretrained=True,
        trained_model_path=str(weights_path),
        name_start_idx=0,          # released checkpoints have no key prefix to strip
        device=device,
    )

    # setup_model loads only the keys that match, and silently leaves the rest at their
    # random initialisation. Check explicitly -- a mismatch here means the architecture
    # settings above (num_layers_regressor / batch_norm / feature_vector_size) are wrong
    # for this checkpoint, and the predictions would be nonsense rather than an error.
    checkpoint_keys = set(torch.load(weights_path, map_location="cpu").keys())
    missing = [k for k in model.state_dict() if k not in checkpoint_keys]
    if missing:
        raise RuntimeError(
            f"'{name}': {len(missing)} model parameters are absent from the checkpoint "
            f"(e.g. {missing[:3]}). The architecture settings do not match this file."
        )

    model.eval()
    return model


def load_models(device):
    models = {}
    for name in ["gait_detection"] + QUALITY_MODELS:
        models[name] = build_model(name, device)
        log(4, f"loaded {name}")
    return models


# --------------------------------------------------------------------------------------
# 5. Gait detection -> walking bouts
# --------------------------------------------------------------------------------------
def predict_windows(model, windows, device):
    """Run a model over all windows. Returns (M,) for classification, (M,) for regression."""
    preds = []
    for i in range(0, len(windows), BATCH_SIZE):
        preds.append(process_batch(windows[i:i + BATCH_SIZE], model, device))
    out = np.concatenate(preds) if preds else np.array([])
    # reshape(-1), not squeeze(): the regression heads return (B, 1) and the classifier
    # returns (B,), but squeeze() would collapse a single-window batch to a 0-d array.
    return out.reshape(-1)


def detect_walking_bouts(gait_model, windows, n_samples, device):
    """Window-level gait/non-gait -> second-level labels -> merged, filtered bouts.

    Returns (second_labels, bout_ids_per_sample) where bout_ids_per_sample is 0 outside
    walking and 1..K inside the K retained bouts.
    """
    window_preds = predict_windows(gait_model, windows, device)
    log(5, f"{int(window_preds.sum())}/{len(window_preds)} windows classified as gait")

    # Each window votes for its centre second, so overlapping windows do not smear
    # the bout boundaries.
    second_labels = np.zeros(n_samples // TARGET_FS, dtype=int)
    second_labels = calc_second_prediction(window_preds, WINDOW_SEC, second_labels)

    if second_labels.sum() == 0:
        # merge_gait_bouts indexes bout_starts[-1] and raises on an all-zero input.
        log(5, "no walking detected -- nothing to estimate")
        return second_labels, np.zeros(n_samples, dtype=int)

    # sec_per_sample = 1 because second_labels is already at 1 Hz.
    sec_per_sample = WINDOW_STEP_LEN / TARGET_FS
    merged = merge_gait_bouts(second_labels, sec_per_sample, MIN_BOUT_SEC, MERGE_GAP_SEC)

    # Expand 1 Hz labels back to 30 Hz so bouts can index the acceleration signal.
    per_sample = np.repeat(merged, TARGET_FS)
    bout_ids = detect_bouts(per_sample)
    n_bouts = len(np.unique(bout_ids[bout_ids != 0]))
    log(5, f"{n_bouts} walking bouts after merging (<{MERGE_GAP_SEC}s gaps) "
           f"and dropping bouts shorter than {MIN_BOUT_SEC}s")
    return merged, bout_ids


# --------------------------------------------------------------------------------------
# 6. Gait quality estimation on walking windows only
# --------------------------------------------------------------------------------------
def collect_walking_windows(acc, bout_ids, index):
    """Re-window inside each bout. Returns windows, per-window bout id, per-window time."""
    windows, window_bout_ids, window_times = [], [], []
    for bout in np.unique(bout_ids[bout_ids != 0]):
        sample_idx = np.where(bout_ids == bout)[0]
        acc_bout = acc[sample_idx]
        for i in range(0, len(acc_bout) - WINDOW_LEN + 1, WINDOW_STEP_LEN):
            windows.append(acc_bout[i:i + WINDOW_LEN])
            window_bout_ids.append(bout)
            window_times.append(index[sample_idx[i]])

    if not windows:
        return np.empty((0, WINDOW_LEN, 3)), np.array([]), []
    return np.stack(windows), np.array(window_bout_ids), window_times


def estimate_quality(models, walking_windows, device):
    """Run the four regression heads, plus the classical autocorrelation regularity."""
    out = {}
    for name in QUALITY_MODELS:
        out[name] = predict_windows(models[name], walking_windows, device)
        log(6, f"{name}: median {np.median(out[name]):.3f}")

    # Signal-processing reference for regularity (autocorrelation of the acceleration
    # magnitude). ElderNet was trained against the lower-back version of this measure,
    # so the two are related but not interchangeable at the wrist.
    out["regularity_sp"] = np.array(
        [calc_regularity(np.linalg.norm(w, axis=1), TARGET_FS) for w in walking_windows]
    )

    # Stride length can also be derived from speed and cadence:
    #   stride length [m] = speed [m/s] * 2 * 60 / cadence [steps/min]
    # Comparing it with the direct estimate is a cheap internal consistency check.
    with np.errstate(divide="ignore", invalid="ignore"):
        out["gait_length_indirect"] = np.where(
            out["cadence"] > 0, 120 * out["gait_speed"] / out["cadence"], np.nan
        )
    return out


# --------------------------------------------------------------------------------------
# 7. Aggregate and save
# --------------------------------------------------------------------------------------
METRIC_COLUMNS = [
    ("gait_speed", "gait_speed_m_s"),
    ("cadence", "cadence_steps_min"),
    ("gait_length", "stride_length_m"),
    ("gait_length_indirect", "stride_length_indirect_m"),
    ("regularity", "regularity_eldernet"),
    ("regularity_sp", "regularity_signal_processing"),
]


def build_tables(preds, window_bout_ids, window_times, second_labels):
    windows_df = pd.DataFrame({"timestamp": window_times, "bout_id": window_bout_ids})
    for key, col in METRIC_COLUMNS:
        windows_df[col] = preds[key]

    metric_cols = [col for _, col in METRIC_COLUMNS]
    bouts_df = (
        windows_df.groupby("bout_id")
        .agg(
            start_time=("timestamp", "min"),
            n_windows=("timestamp", "size"),
            **{col: (col, "median") for col in metric_cols},
        )
        .reset_index()
    )
    # A bout of W one-second windows spans W + 9 seconds of signal.
    bouts_df.insert(2, "duration_s", bouts_df["n_windows"] + WINDOW_SEC - 1)

    summary = {
        "walking_time_min": float(second_labels.sum()) / 60.0,
        "n_bouts": int(bouts_df.shape[0]),
        "n_walking_windows": int(windows_df.shape[0]),
    }
    for col in metric_cols:
        summary[f"{col}_median"] = float(np.nanmedian(windows_df[col]))
        summary[f"{col}_p10"] = float(np.nanpercentile(windows_df[col], 10))
        summary[f"{col}_p90"] = float(np.nanpercentile(windows_df[col], 90))
    return windows_df, bouts_df, summary


def save_outputs(outdir, windows_df, bouts_df, summary):
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    windows_df.to_csv(outdir / "windows.csv", index=False)
    bouts_df.to_csv(outdir / "bouts.csv", index=False)
    lines = [f"{k}: {v:.4f}" if isinstance(v, float) else f"{k}: {v}"
             for k, v in summary.items()]
    (outdir / "summary.txt").write_text("\n".join(lines) + "\n")
    log(7, f"wrote windows.csv, bouts.csv, summary.txt to {outdir}")
    print("\n".join(lines))


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(
        description="ElderNet inference tutorial: gait detection -> gait quality.")
    p.add_argument("--input", help="Path to an (N, 3) acceleration file (.npy or .csv), in g.")
    p.add_argument("--demo", action="store_true",
                   help="Run on a synthetic signal instead of a file (plumbing check only).")
    p.add_argument("--fs", type=float, default=None,
                   help="Sampling rate of the input in Hz (required with --input).")
    p.add_argument("--start-time", default="2026-01-01 08:00:00",
                   help="Timestamp of the first sample, used to label the outputs.")
    p.add_argument("--use-actipy", action="store_true",
                   help="Calibrate gravity and detect non-wear with actipy "
                        "(recommended for real multi-day recordings).")
    p.add_argument("--outdir", default=str(REPO_ROOT / "tutorials" / "output"))
    return p.parse_args()


def main():
    args = parse_args()
    if not args.demo and not args.input:
        raise SystemExit("Provide --input <file> --fs <hz>, or --demo to try the pipeline.")
    if args.input and args.fs is None:
        raise SystemExit("--fs is required with --input (the sampling rate of your file).")
    if args.fs is not None and args.fs < TARGET_FS:
        raise SystemExit(
            f"--fs must be at least {TARGET_FS} Hz (got {args.fs}). The models run at "
            f"{TARGET_FS} Hz; upsampling a slower recording will not recover gait content.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(0, f"device: {device}")

    # 1. Load
    if args.demo:
        acc, fs = make_demo_signal()
        log(1, f"synthetic demo signal: {acc.shape} at {fs} Hz "
               "(results are meaningless -- this only checks the pipeline runs)")
    else:
        acc, fs = load_acceleration(args.input), args.fs
        log(1, f"loaded {acc.shape} from {args.input} at {fs} Hz")

    # 2. Preprocess
    acc, index = preprocess(acc, fs, args.start_time, args.use_actipy)
    log(2, f"{len(acc)} samples at {TARGET_FS} Hz "
           f"({len(acc) / TARGET_FS / 60:.1f} min)")

    # 3. Window
    windows, starts = make_windows(acc)
    log(3, f"{windows.shape[0]} windows of shape {windows.shape[1:]} "
           "(the model sees them transposed to 3 x 300)")

    # 4. Models
    models = load_models(device)

    # 5. Detect gait
    second_labels, bout_ids = detect_walking_bouts(
        models["gait_detection"], windows, len(acc), device)

    walking_windows, window_bout_ids, window_times = collect_walking_windows(
        acc, bout_ids, index)
    demo_fallback = False
    if walking_windows.shape[0] == 0:
        if not args.demo:
            log(6, "no walking windows -- stopping before gait quality estimation")
            return
        # The demo signal is synthetic and the detector is right to reject it. Run the
        # regressors on every window anyway, so a first-time user still sees all five
        # checkpoints produce output. Never do this on real data: the quality models
        # return confident, meaningless numbers off walking (see README, step 6).
        demo_fallback = True
        log(6, "no gait detected in the synthetic signal -- expected, it is not real "
               "gait. Running the regressors on all windows as a PLUMBING CHECK ONLY; "
               "the numbers below are not gait estimates.")
        walking_windows = windows
        window_bout_ids = np.ones(windows.shape[0], dtype=int)
        window_times = [index[i] for i in starts]
    else:
        log(6, f"estimating gait quality on {walking_windows.shape[0]} walking windows")

    # 6. Estimate quality
    preds = estimate_quality(models, walking_windows, device)

    # 7. Aggregate
    windows_df, bouts_df, summary = build_tables(
        preds, window_bout_ids, window_times, second_labels)
    if demo_fallback:
        summary["plumbing_check_only"] = (
            "no gait detected -- these are NOT gait estimates")
    save_outputs(args.outdir, windows_df, bouts_df, summary)


if __name__ == "__main__":
    main()
