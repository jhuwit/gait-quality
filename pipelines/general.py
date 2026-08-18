"""Run ElderNet on any supported accelerometer recording.

    python -m pipelines.general --input wrist.cwa
    python -m pipelines.general --input wrist.npy --fs 100
    python -m pipelines.general --input recordings/ --outdir results/

Reads Axivity .cwa, ActiGraph .gt3x, GENEActiv .bin, MATLAB .mat, .npy and .csv (each
also .gz), detects walking bouts, and estimates gait speed, cadence, stride length,
stride regularity and step count for each one.

Outputs, per recording:

    <name>_windows.csv   one row per 10-second walking window
    <name>_bouts.csv     one row per walking bout, median of each metric
    summary.csv          one row per recording, appended across the whole run

What the models assume, and what they will not tell you:

    Wrist-worn, gravity-calibrated, units of g. Other placements are out of distribution
    and produce reasonable-looking numbers that are not trustworthy.
    Older adults, including impaired gait. Expect a shift on young healthy cohorts.
    Quality metrics are only meaningful on detected walking.

Reading .cwa, .gt3x and .bin requires a Java runtime on PATH; actipy shells out to it.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

from gait_quality import detection, preprocessing, quality
from gait_quality.config import load_config
from gait_quality.io import read_recording, SUPPORTED_SUFFIXES
from gait_quality.weights import build_model

logger = logging.getLogger("pipelines.general")

MODEL_NAMES = list(quality.QUALITY_MODELS) + ["step_count"]


def load_models(cfg, device):
    """Build every model once; they are reused across recordings."""
    models = {}
    for name in ["gait_detection"] + MODEL_NAMES:
        block = cfg.models[name]
        path = Path(block.trained_model_path)
        if not path.exists():
            if name == "gait_detection":
                # Fatal, unlike the metric models below: without a detector there are no
                # bouts, and the quality models are only meaningful on detected walking.
                raise SystemExit(
                    f"Gait detection checkpoint missing: {path}. This one is required -- "
                    f"every other model runs only on the bouts it finds, so there is "
                    f"nothing to estimate without it."
                )
            logger.warning("%s checkpoint missing (%s); that metric will be blank",
                           name, path)
            continue
        models[name] = build_model(block, epoch_len=cfg.pipeline.epoch_len, device=device)
    return models


def resolve_nonwear(mode: str, recording, cfg) -> bool:
    """Decide whether to run non-wear detection and wear-time validation.

    Wear-time validation requires min_wear_hours (72 by default) of data. Applying it to a
    short clip rejects the recording and produces nothing, which reads as a broken tool.
    In 'auto' the check is enabled only when the recording is actually long enough.
    """
    if mode == "on":
        return True
    if mode == "off":
        return False

    min_hours = cfg.pipeline.get("min_wear_hours", 72.0)
    hours = recording.duration_sec / 3600
    if hours >= min_hours:
        return True

    logger.info(
        "Recording is %.1f h, under the %.0f h wear-time minimum, so non-wear detection "
        "and wear-time validation are off for it (--nonwear on to force them). "
        "Calibration and resampling still run.", hours, min_hours)
    return False


def process_recording(path: Path, models, cfg, device, outdir: Path, args) -> dict | None:
    """One recording end to end. Returns its summary row, or None if nothing came out."""
    logger.info("Reading %s", path.name)
    recording = read_recording(path, fs=args.fs, device_hint=args.device_hint)
    logger.info("  %s", recording)

    df = preprocessing.preprocess(
        recording, cfg.pipeline,
        detect_nonwear=resolve_nonwear(args.nonwear, recording, cfg),
    )
    if df is None:
        logger.warning("  %s: nothing usable after preprocessing", path.name)
        return None

    acc = df[["x", "y", "z"]].to_numpy()
    second_labels, bouts = detection.find_bouts(acc, models["gait_detection"], device,
                                                cfg.pipeline)
    logger.info("  %d bouts, %.1f min walking", len(bouts), second_labels.sum() / 60)

    windows = quality.estimate_quality(acc, bouts, models, cfg.pipeline,
                                       device=device, index=df.index)

    stem = path.name
    for suffix in (".gz", *SUPPORTED_SUFFIXES):
        if stem.lower().endswith(suffix):
            stem = stem[: -len(suffix)]
    stem = stem or path.stem

    if not windows.empty:
        windows.to_csv(outdir / f"{stem}_windows.csv", index=False)
        quality.summarise_bouts(windows).to_csv(outdir / f"{stem}_bouts.csv", index=False)

    summary = {"recording": path.name, "device": recording.device,
               "fs_hz": recording.fs, "start_time": recording.start_time,
               "duration_hours": round(recording.duration_sec / 3600, 3),
               "calibration_ok": df.attrs.get("CalibOK")}
    summary.update(quality.summarise_recording(windows, second_labels))
    return summary


def gather_inputs(target: Path) -> list[Path]:
    if target.is_file():
        return [target]
    if not target.is_dir():
        raise SystemExit(f"No such file or directory: {target}")

    files = sorted(p for p in target.rglob("*")
                   if p.is_file()
                   and any(p.name.lower().endswith(s) or p.name.lower().endswith(s + ".gz")
                           for s in SUPPORTED_SUFFIXES))
    if not files:
        raise SystemExit(
            f"No supported recordings under {target}. "
            f"Looked for: {', '.join(SUPPORTED_SUFFIXES)} (optionally .gz)."
        )
    return files


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m pipelines.general",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--input", required=True, type=Path,
                        help="Recording, or a directory to search recursively.")
    parser.add_argument("--fs", type=float, default=None,
                        help="Sampling rate in Hz. Required for .npy and for .csv without "
                             "timestamps; overrides the file's own rate when given.")
    parser.add_argument("--device-hint", choices=["Axivity", "GENEActiv"], default=None,
                        help="Disambiguate a .mat whose layout is unclear.")
    parser.add_argument("--outdir", type=Path, default=Path("output"),
                        help="Where to write the CSVs (default: ./output).")
    parser.add_argument("--config", type=Path, default=None,
                        help="Pipeline config (default: pipelines/config.yaml).")
    parser.add_argument("--nonwear", choices=["auto", "on", "off"], default="auto",
                        help="Non-wear detection and wear-time validation. 'auto' enables "
                             "them only for recordings at least min_wear_hours long.")
    parser.add_argument("--device", default=None,
                        help="Torch device (default: cuda when available).")
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(message)s",
    )

    import torch
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    cfg = load_config(args.config)
    args.outdir.mkdir(parents=True, exist_ok=True)

    logger.info("Device: %s", device)
    models = load_models(cfg, device)

    recordings = gather_inputs(args.input)
    logger.info("%d recording(s) to process", len(recordings))

    summaries, failures = [], []
    for path in recordings:
        try:
            summary = process_recording(path, models, cfg, device, args.outdir, args)
            if summary is not None:
                summaries.append(summary)
        except Exception as e:                      # noqa: BLE001 - one bad file must not
            logger.error("  %s failed: %s: %s", path.name, type(e).__name__, e)
            failures.append((path.name, f"{type(e).__name__}: {e}"))

    if summaries:
        summary_path = args.outdir / "summary.csv"
        pd.DataFrame(summaries).to_csv(summary_path, index=False)
        logger.info("Wrote %s (%d recording(s))", summary_path, len(summaries))

    # Failures are reported explicitly rather than left as a gap in the output, so a
    # missing recording is never mistaken for one that produced no walking.
    if failures:
        failure_path = args.outdir / "failures.csv"
        pd.DataFrame(failures, columns=["recording", "error"]).to_csv(failure_path,
                                                                     index=False)
        logger.error("%d of %d recording(s) failed; see %s",
                     len(failures), len(recordings), failure_path)

    if not summaries:
        logger.error("No recording produced any output.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
