"""The RUSH MAP pipeline: everything study-specific, nothing else.

    python -m pipelines.rush --data-path D:/actigraphy/axivity/raw_data --outdir out/

What lives here rather than in ``gait_quality`` or ``pipelines/general.py``:

  * RUSH filename conventions, and the subject IDs encoded in them
  * per-subject output files, one CSV per subject rather than one table per run
  * resumability -- a completed subject is skipped, a failed one is recorded and not
    retried, so a run over 1500 recordings can be interrupted and resumed
  * the daily physical-activity stage

Everything else -- reading, preprocessing, detection, quality estimation -- comes from the
core, so this pipeline and ``pipelines/general.py`` cannot drift apart in their science.

Not ported from the older production pipeline: the signal-processing texture features
(sample entropy, PSD shape, arm swing) and the sleep and rest-activity stages. Those are
separate analyses rather than part of the gait chain, and are still in
``D:/RUSH/rush_pipeline/extraction``.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from pathlib import Path

import pandas as pd

from gait_quality import detection, preprocessing, quality
from gait_quality.config import load_config
from gait_quality.io import read_recording
from gait_quality.weights import build_model

logger = logging.getLogger("pipelines.rush")

MODEL_NAMES = list(quality.QUALITY_MODELS) + ["step_count"]

# Written for an excluded subject so every completed subject has a bouts file.
BOUT_COLUMNS = (["subject_id", "bout_id", "n_windows", "duration_sec"]
                + list(quality.QUALITY_MODELS.values())
                + ["step_count", "stride_length_indirect_m",
                   "regularity_signal_processing", "day"])

INPUT_PATTERNS = ("*.mat", "*.cwa", "*.cwa.gz", "*.bin", "*.bin.gz")
EXCLUDE_NAMES = ("UpSideDown", "WearTime", "Temp.mat", "Time.mat", "info.mat")
EXCLUDE_FOLDERS = {"doubles", "small_amount_data", "duplicate", "old", "old2",
                   "backup", "deleted"}

# RUSH MAP/ROS project IDs are exactly 8 digits, leading zeros included. A GENEActiv
# filename with any other length is a hand-typing error made at download time; the
# correctly named sibling recording is normally present, so rejecting the malformed one
# lets the good one through rather than inventing a subject.
GENEACTIVE_PROJID_DIGITS = 8


# ----------------------------------------------------------------------------------
# Subject identity
# ----------------------------------------------------------------------------------

def parse_subject_id(file_path) -> str | None:
    """Subject ID from a RUSH filename, or None if it does not look like one.

    Handles the Axivity and GENEActiv conventions, and two delivery quirks seen in
    practice: stray whitespace inside the name, and a Windows ' (1)' duplicate suffix.
    Returning None means "skip this file" -- test recordings and malformed names should
    not become subjects.
    """
    name = Path(file_path).name
    for compound in (".cwa.gz", ".bin.gz"):
        if name.endswith(compound):
            stem = name[: -len(compound)]
            break
    else:
        stem = Path(file_path).stem

    stem = re.sub(r"\s*\(\d+\)\s*$", "", stem)   # trailing " (1)"
    stem = re.sub(r"\s+", "", stem)              # inner whitespace

    # Axivity with the year/month in the filename: 2020_03_23002_10262879_03_02212020
    if re.match(r"^20\d{2}_", stem):
        match = re.match(r"^\d{4}_\d+_\d+_(\d+)_(\d+)", stem)
        if match:
            return f"{match.group(1)}_{match.group(2)}"

    # Axivity with the year/month in the parent directories: 22995_10178274_00_08222024
    match = re.match(r"^\d+_(\d+)_(\d+)_\d+$", stem)
    if match:
        return f"{match.group(1)}_{match.group(2)}"

    # GENEActiv: 00582981-00-01162018_left wrist_...
    match = re.match(r"^(\d+)[-_](\d+)", stem)
    if match:
        projid = match.group(1)
        if not (projid.isdigit() and len(projid) == GENEACTIVE_PROJID_DIGITS):
            logger.warning("Skipping %s: project ID %r is not %d digits (likely a typo)",
                           Path(file_path).name, projid, GENEACTIVE_PROJID_DIGITS)
            return None
        return f"{int(projid)}_{int(match.group(2))}"

    logger.warning("Skipping %s: no recognisable subject ID", Path(file_path).name)
    return None


def list_recordings(root: Path) -> list[Path]:
    """Every RUSH recording under ``root``, excluding the known non-data files."""
    found, seen = [], set()
    for pattern in INPUT_PATTERNS:
        for path in sorted(root.rglob(pattern)):
            if path in seen:
                continue
            if any(bad in path.name for bad in EXCLUDE_NAMES):
                continue
            if any(part in EXCLUDE_FOLDERS for part in path.parts):
                continue
            seen.add(path)
            found.append(path)
    return found


# ----------------------------------------------------------------------------------
# Resumability
# ----------------------------------------------------------------------------------

def done_marker(outdir: Path, subject_id: str) -> Path:
    return outdir / "_state" / f"{subject_id}.done"


def mark_done(outdir: Path, subject_id: str) -> None:
    path = done_marker(outdir, subject_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("", encoding="utf-8")


def failed_marker(outdir: Path, subject_id: str) -> Path:
    return outdir / "_state" / f"{subject_id}.failed"


def record_failure(outdir: Path, subject_id: str, error: str) -> None:
    """Persist a failure so a resumed run does not replay a poison file forever."""
    path = failed_marker(outdir, subject_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"subject_id": subject_id, "error": error}, indent=2),
                    encoding="utf-8")


# ----------------------------------------------------------------------------------
# Per subject
# ----------------------------------------------------------------------------------

def process_subject(path: Path, subject_id: str, models, cfg, device,
                    outdir: Path, fs=None) -> dict:
    """One recording end to end; writes its CSVs and returns a summary row."""
    recording = read_recording(path, fs=fs)
    logger.info("  %s", recording)

    df = preprocessing.preprocess(recording, cfg.pipeline)
    if df is None:
        # Not an error: the subject did not meet the wear-time criteria. An empty bouts
        # file is still written, so "marked done" always implies "has an output file" and
        # downstream code never has to distinguish absent from empty.
        _write_csv(outdir / "bouts", subject_id, pd.DataFrame(columns=BOUT_COLUMNS))
        return {"subject_id": subject_id, "recording": path.name,
                "excluded": "insufficient_wear_time"}

    acc = df[["x", "y", "z"]].to_numpy()

    enmo = preprocessing.compute_enmo(acc)
    daily_pa = preprocessing.compute_daily_pa(enmo, cfg.pipeline.resampled_hz)
    _write_daily_pa(outdir, subject_id, daily_pa)

    second_labels, bouts = detection.find_bouts(acc, models["gait_detection"], device,
                                                cfg.pipeline)
    windows = quality.estimate_quality(acc, bouts, models, cfg.pipeline,
                                       device=device, index=df.index)

    bout_table = quality.summarise_bouts(windows)
    if not bout_table.empty:
        bout_table.insert(0, "subject_id", subject_id)
        # Day index within the recording, from each bout's first sample.
        samples_per_day = int(24 * 3600 * cfg.pipeline.resampled_hz)
        first_sample = windows.groupby("bout_id")["start_sample"].min()
        bout_table["day"] = (bout_table["bout_id"].map(first_sample)
                             // samples_per_day).astype(int)

    _write_csv(outdir / "bouts", subject_id, bout_table)
    if not windows.empty:
        windows_out = windows.copy()
        windows_out.insert(0, "subject_id", subject_id)
        _write_csv(outdir / "windows", subject_id, windows_out)

    summary = {"subject_id": subject_id, "recording": path.name,
               "device": recording.device, "fs_hz": recording.fs,
               "wear_days": daily_pa["num_days"],
               "calibration_ok": df.attrs.get("CalibOK")}
    summary.update(quality.summarise_recording(windows, second_labels))
    return summary


def _write_csv(folder: Path, subject_id: str, frame: pd.DataFrame) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    frame.to_csv(folder / f"{subject_id}.csv", index=False)


def _write_daily_pa(outdir: Path, subject_id: str, daily_pa: dict) -> None:
    if daily_pa["num_days"] == 0:
        return
    frame = pd.DataFrame({
        "day": range(daily_pa["num_days"]),
        "daily_pa_mean": daily_pa["daily_pa_mean"],
        "daily_pa_std": daily_pa["daily_pa_std"],
    })
    tdpa = daily_pa["tdpa"]
    frame["tdpa"] = list(tdpa) + [float("nan")] * (len(frame) - len(tdpa))
    _write_csv(outdir / "daily_pa", subject_id, frame)


# ----------------------------------------------------------------------------------
# Driver
# ----------------------------------------------------------------------------------

def main(argv=None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(levelname)s %(message)s")

    import torch
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    cfg = load_config(args.config)
    args.outdir.mkdir(parents=True, exist_ok=True)
    (args.outdir / "_state").mkdir(exist_ok=True)

    models = {name: build_model(cfg.models[name], epoch_len=cfg.pipeline.epoch_len,
                                device=device)
              for name in ["gait_detection"] + MODEL_NAMES}

    recordings = list_recordings(args.data_path)
    logger.info("Found %d recording(s) under %s", len(recordings), args.data_path)
    if args.limit:
        recordings = recordings[: args.limit]
        logger.info("Limited to the first %d", len(recordings))

    summaries, skipped, failed = [], 0, 0
    for i, path in enumerate(recordings, 1):
        subject_id = parse_subject_id(path)
        if subject_id is None:
            skipped += 1
            continue

        if done_marker(args.outdir, subject_id).exists() and not args.force:
            logger.debug("[%d/%d] %s already done", i, len(recordings), subject_id)
            skipped += 1
            continue
        if failed_marker(args.outdir, subject_id).exists() and not args.retry_failed:
            logger.debug("[%d/%d] %s previously failed; --retry-failed to try again",
                         i, len(recordings), subject_id)
            skipped += 1
            continue

        logger.info("[%d/%d] %s", i, len(recordings), subject_id)
        try:
            summary = process_subject(path, subject_id, models, cfg, device,
                                      args.outdir, fs=args.fs)
            summaries.append(summary)
            mark_done(args.outdir, subject_id)
            failed_marker(args.outdir, subject_id).unlink(missing_ok=True)
        except Exception as e:                              # noqa: BLE001
            failed += 1
            logger.error("  %s failed: %s: %s", subject_id, type(e).__name__, e)
            record_failure(args.outdir, subject_id, f"{type(e).__name__}: {e}")
        finally:
            if device == "cuda":
                torch.cuda.empty_cache()

        if summaries and len(summaries) % 10 == 0:
            _write_summary(args.outdir, summaries)

    if summaries:
        _write_summary(args.outdir, summaries)

    logger.info("Processed %d, skipped %d, failed %d", len(summaries), skipped, failed)
    return 0 if summaries or not recordings else 1


def _write_summary(outdir: Path, summaries: list[dict]) -> None:
    """Written incrementally so a long run is never all-or-nothing."""
    pd.DataFrame(summaries).to_csv(outdir / "subject_summary.csv", index=False)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m pipelines.rush", description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-path", required=True, type=Path,
                        help="Root directory of RUSH recordings, searched recursively.")
    parser.add_argument("--outdir", required=True, type=Path,
                        help="Output directory. Never write into an existing production "
                             "output directory.")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--fs", type=float, default=None,
                        help="Override the sampling rate. Axivity .mat exports carry "
                             "none and assume 50 Hz.")
    parser.add_argument("--limit", type=int, default=None,
                        help="Process at most N recordings, for smoke tests.")
    parser.add_argument("--force", action="store_true",
                        help="Reprocess subjects already marked done.")
    parser.add_argument("--retry-failed", action="store_true",
                        help="Retry subjects that previously failed.")
    parser.add_argument("--device", default=None)
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser.parse_args(argv)


if __name__ == "__main__":
    sys.exit(main())
