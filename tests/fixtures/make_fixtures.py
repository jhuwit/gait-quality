"""Regenerate the committed test fixtures.

The test suite needs a real walking signal, but the Mobilise-D TVS data cannot be
redistributed and the parsed dataset is gitignored. What *can* be committed is a single
reconstructed walking bout: one participant, one bout, ~27 minutes of continuous
30 Hz wrist acceleration.

The parsed dataset stores 10-second windows with 9 seconds of overlap, so consecutive
windows from the same bout advance by exactly 1 second (30 samples). A contiguous run of
such windows can therefore be stitched back into the original signal by taking the first
window whole and then the last 30 samples of each subsequent window.

Run from the repository root:

    python tests/fixtures/make_fixtures.py

This only needs re-running if the parsed dataset changes. The committed .npy and the
md5 recorded in tests/fixtures/README.md are the source of truth for the tests.
"""

import hashlib
import pickle
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = REPO_ROOT / "data_parsing" / "ten_seconds_windows_overlap_9sec_0.5nan_ratio" / "Test"
OUT_PATH = Path(__file__).parent / "real_bout.npy"

WINDOW_LEN = 300   # 10 s at 30 Hz
STEP_LEN = 30      # 1 s at 30 Hz (windows overlap by 9 s)


def _load(name):
    with open(DATA_ROOT / name, "rb") as f:
        return pickle.load(f)


def longest_contiguous_bout(subjects, bout_ids):
    """Index range of the longest run of windows sharing a subject and bout id."""
    keys = [f"{s}_{b}" for s, b in zip(subjects, bout_ids)]
    best_len, best_start = 0, 0
    i = 0
    while i < len(keys):
        j = i
        while j + 1 < len(keys) and keys[j + 1] == keys[i]:
            j += 1
        if j - i + 1 > best_len:
            best_len, best_start = j - i + 1, i
        i = j + 1
    return best_start, best_len


def stitch(windows):
    """Rebuild the continuous signal from overlapping windows (N, 300, 3) -> (M, 3)."""
    return np.concatenate(
        [windows[0]] + [w[-STEP_LEN:] for w in windows[1:]],
        axis=0,
    )


def main():
    if not DATA_ROOT.exists():
        raise SystemExit(
            f"Parsed dataset not found at {DATA_ROOT}.\n"
            "Run data_parsing/MOBILISE_D_parsing.py first. The committed fixture only "
            "needs regenerating if that dataset changes."
        )

    acc = np.asarray(_load("acc.p"))
    subjects = np.asarray(_load("subjects.p"))
    bout_ids = np.asarray(_load("bout_id.p"))

    # The parser writes (N, 300, 3); tolerate the transposed layout too.
    if acc.shape[1] == 3:
        acc = np.transpose(acc, (0, 2, 1))

    start, length = longest_contiguous_bout(subjects, bout_ids)
    signal = stitch(acc[start:start + length]).astype(np.float32)

    np.save(OUT_PATH, signal)

    md5 = hashlib.md5(OUT_PATH.read_bytes()).hexdigest()
    print(f"subject/bout : {subjects[start]} bout {bout_ids[start]}")
    print(f"windows      : {length}")
    print(f"signal       : {signal.shape} ({len(signal) / 30 / 60:.2f} min at 30 Hz)")
    print(f"magnitude    : median {np.median(np.linalg.norm(signal, axis=1)):.4f} g")
    print(f"written      : {OUT_PATH} ({OUT_PATH.stat().st_size / 1e6:.2f} MB)")
    print(f"md5          : {md5}")


if __name__ == "__main__":
    main()
