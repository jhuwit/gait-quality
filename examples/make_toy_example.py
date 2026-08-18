"""Regenerate the committed toy recording from the Mobilise-D TVS download.

`examples/toy_wrist.csv.gz` is a 13-minute excerpt of one participant's free-living wrist
acceleration, committed so that anyone can check their installation reproduces the
reference outputs in `examples/expected/`. See examples/README.md for provenance,
attribution and the licence under which the excerpt is redistributed.

Everything here is fixed: participant, wrist unit, sample range, rounding, timestamps.
There is no sampling and no RNG, so a rerun on the same TVS release reproduces the
committed file byte for byte -- the gzip member is written with mtime=0 so even the md5
is stable.

    python examples/make_toy_example.py --tvs-root /path/to/extracted/cohorts

Needs only scipy + pandas: the TVS recordings are MATLAB v5 structs, read with
scipy.io.loadmat (no HDF5, no Java, no actipy). Peak memory is a few GB, because loadmat
reads the whole 500 MB recording before we slice it.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io as sio
from scipy.io.matlab import mat_struct

# ---------------------------------------------------------------- what is extracted
#
# Chosen for the mix rather than for the cleanest gait: the range holds ten reference
# walking bouts separated by genuine non-walking, so detection has to do real work. A
# slice of pure walking would pass a broken bout merger.
COHORT = "PD"
PARTICIPANT = "4010"
RECORDING = "Free-living"

# Sample indices into the wrist unit's Acc array, at its native 100 Hz.
START_SAMPLE = 6_000
END_SAMPLE = 84_000

SOURCE_FS = 100

# Synthetic, deliberately: the excerpt carries no real recording date. The true
# StartDateTime is in the TVS release for anyone who needs it; nothing downstream uses it
# beyond filling `start_time` in summary.csv, and a fixed value keeps that column stable
# across regenerations.
START_TIME = "2020-01-01 00:00:00"

# 1e-6 g is far below the sensor's noise floor, so rounding here is lossless in practice
# and keeps the committed file about a third smaller than full float repr.
DECIMALS = 6

DEFAULT_OUT = Path(__file__).resolve().parent / "toy_wrist.csv.gz"


# ---------------------------------------------------------------- MATLAB struct access

def _todict(obj):
    return {k: _todict(v) if isinstance(v, mat_struct) else v
            for k, v in obj.__dict__.items()}


def loadmat(path: Path) -> dict:
    """Same reader as data_parsing/MOBILISE_D_parsing.py, kept local so this script stands
    alone (that module parses CLI arguments at import time)."""
    data = sio.loadmat(str(path), struct_as_record=False, squeeze_me=True)
    return {k: (_todict(v) if isinstance(v, mat_struct) else v) for k, v in data.items()}


def find_recording(tvs_root: Path) -> Path:
    """Locate data.mat under either extraction layout.

    Each Zenodo cohort ZIP contains a top-level cohort folder, so extracting them all into
    one directory gives <root>/PD/PD/4010/..., while extracting each into place gives
    <root>/PD/4010/... . Both are common; accept either rather than making the caller
    reshuffle their download.
    """
    candidates = [
        tvs_root / COHORT / COHORT / PARTICIPANT / RECORDING / "data.mat",
        tvs_root / COHORT / PARTICIPANT / RECORDING / "data.mat",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise SystemExit(
        f"{COHORT}{PARTICIPANT} {RECORDING} not found under {tvs_root}. Looked for:\n  "
        + "\n  ".join(str(c) for c in candidates)
        + "\n\nDownload the TVS v1.0.2 cohort ZIPs from https://zenodo.org/records/15861907"
          " and extract them, then pass --tvs-root <the directory holding the cohort"
          " folders>."
    )


def wrist_unit(su_indip: dict) -> tuple[dict, str]:
    for side in ("LeftWrist", "RightWrist"):
        if su_indip.get(side) is not None:
            return su_indip[side], side
    raise SystemExit(f"{COHORT}{PARTICIPANT} has no INDIP wrist unit in this release.")


def reference_bouts(recording: dict) -> list[tuple[float, float]]:
    """INDIP reference walking bouts as (start, end) in samples at SOURCE_FS."""
    bouts = np.atleast_1d(recording["Standards"]["INDIP"]["MicroWB"])
    spans = []
    for bout in bouts:
        if bout is None:
            continue
        contacts = np.atleast_2d(bout.Stride_InitialContacts)
        spans.append((float(contacts[0, 0]), float(contacts[-1, 1])))
    return sorted(spans)


# ---------------------------------------------------------------- writing

def write_csv_gz(frame: pd.DataFrame, out_path: Path) -> None:
    r"""Write a gzip CSV that is byte-identical on every run.

    The gzip header stores an mtime, and -- when it can see one -- the name of the file
    being compressed. Both would make the md5 differ between runs, or between one output
    path and another, so both are suppressed: mtime=0 and an empty filename. Without the
    empty filename, passing --out writes different bytes for identical data.
    newline="\n" keeps the bytes identical on Windows.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as raw:
        with gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as gz:
            with io.TextIOWrapper(gz, encoding="utf-8", newline="\n") as text:
                frame.to_csv(text, index=False, float_format=f"%.{DECIMALS}f")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tvs-root", type=Path, default=Path("cohorts"),
                        help="Directory holding the extracted TVS cohort folders "
                             "(default: cohorts/).")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT,
                        help=f"Output file (default: {DEFAULT_OUT}).")
    args = parser.parse_args()

    source = find_recording(args.tvs_root)
    print(f"reading      : {source}")
    recording = loadmat(source)["data"]["TimeMeasure1"]["Recording4"]

    wrist, side = wrist_unit(recording["SU_INDIP"])
    fs = float(wrist["Fs"]["Acc"])
    if fs != SOURCE_FS:
        raise SystemExit(
            f"Expected {SOURCE_FS} Hz wrist data, got {fs:g} Hz. The committed excerpt and "
            f"its reference outputs assume {SOURCE_FS} Hz; a different rate means a "
            f"different release, so the sample range above no longer picks out the same "
            f"stretch of recording."
        )

    acc = np.asarray(wrist["Acc"], dtype=np.float64)
    if len(acc) < END_SAMPLE:
        raise SystemExit(
            f"Recording is {len(acc)} samples, shorter than the {END_SAMPLE}-sample end of "
            f"the excerpt. This is not the release the excerpt was cut from."
        )

    excerpt = acc[START_SAMPLE:END_SAMPLE]
    n = len(excerpt)
    index = pd.date_range(START_TIME, periods=n, freq=pd.Timedelta(seconds=1 / SOURCE_FS))
    frame = pd.DataFrame({
        "time": index.strftime("%Y-%m-%d %H:%M:%S.%f"),
        "x": excerpt[:, 0], "y": excerpt[:, 1], "z": excerpt[:, 2],
    })

    write_csv_gz(frame, args.out)

    md5 = hashlib.md5(args.out.read_bytes()).hexdigest()
    print(f"participant  : {COHORT}{PARTICIPANT} {RECORDING}, INDIP {side}")
    print(f"samples      : [{START_SAMPLE}, {END_SAMPLE}) of {len(acc)} at {SOURCE_FS:g} Hz")
    print(f"excerpt      : {n} samples, {n / SOURCE_FS / 60:.2f} min")
    print(f"magnitude    : median {np.median(np.linalg.norm(excerpt, axis=1)):.4f} g")
    print(f"written      : {args.out} ({args.out.stat().st_size / 1e6:.2f} MB)")
    print(f"md5          : {md5}")

    spans = [(s, e) for s, e in reference_bouts(recording)
             if e > START_SAMPLE and s < END_SAMPLE]
    walking = sum(min(e, END_SAMPLE) - max(s, START_SAMPLE) for s, e in spans)
    print(f"\nINDIP reference walking bouts inside the excerpt "
          f"({walking / n:.0%} of it is walking):")
    print("    start_s      end_s   duration_s")
    for start, end in spans:
        rel_start = (max(start, START_SAMPLE) - START_SAMPLE) / SOURCE_FS
        rel_end = (min(end, END_SAMPLE) - START_SAMPLE) / SOURCE_FS
        print(f"  {rel_start:9.2f}  {rel_end:9.2f}  {rel_end - rel_start:11.2f}")


if __name__ == "__main__":
    main()
