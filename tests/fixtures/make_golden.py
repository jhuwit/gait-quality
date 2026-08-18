"""Record a signature of the extraction pipeline's output, as the reference for the port.

gait_quality/preprocessing.py is a port of D:/RUSH/rush_pipeline/extraction/preprocessing.py.
"Ported correctly" means "produces identical output", so this script runs the original on
fixed inputs and records what came out. tests/test_preprocessing.py checks the port against
the committed record, which works on any machine -- including one without the D: drive,
where a live comparison would silently skip.

What is stored is a *signature* per output rather than the raw arrays: shape, a sha256 of
the values rounded to 1e-9, summary statistics, and the first few rows. That is a few kB
instead of several MB, and the statistics make a failure message diagnostic rather than
just "the hash changed".

Run from the repository root, on a machine with the extraction pipeline available:

    python tests/fixtures/make_golden.py

Inputs are synthetic and built deterministically here, so nothing participant-derived is
committed. Re-run only when the reference implementation changes.
"""

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

EXTRACTION = Path("D:/RUSH/rush_pipeline/extraction/preprocessing.py")
OUT_PATH = Path(__file__).parent / "golden" / "preprocessing.json"

TARGET_FS = 30
SLOW_FS = 1          # multi-day cases use 1 Hz so the arrays stay small


# ----------------------------------------------------------------- fixed inputs

def acc_input():
    rng = np.random.default_rng(0)
    acc = rng.normal(0, 0.05, size=(1000, 3))
    acc[:, 1] += 1.0
    return acc


def gappy_frame():
    """Three days at 1 Hz with a 30-minute gap and a 5-hour gap."""
    index = pd.date_range("2026-03-02 00:00:00", periods=3 * 24 * 3600,
                          freq="1s", name="time")
    rng = np.random.default_rng(1)
    values = rng.normal(0, 0.05, size=(len(index), 3))
    values[:, 1] += 1.0
    df = pd.DataFrame(values, index=index, columns=["x", "y", "z"])

    df.iloc[3600:3600 + 30 * 60] = np.nan          # 30 min -> imputable
    df.iloc[100000:100000 + 5 * 3600] = np.nan     # 5 h    -> too long
    return df


def segmented_frame():
    """Valid / NaN / longer valid / NaN / short valid."""
    index = pd.date_range("2026-03-02 00:00:00", periods=1000, freq="1s", name="time")
    df = pd.DataFrame(np.ones((1000, 3)), index=index, columns=["x", "y", "z"])
    df.iloc[100:150] = np.nan
    df.iloc[700:720] = np.nan
    return df


def multiday_frame():
    index = pd.date_range("2026-03-02 06:00:00", periods=3 * 24 * 3600,
                          freq="1s", name="time")
    return pd.DataFrame(np.ones((len(index), 3)), index=index, columns=["x", "y", "z"])


def enmo_input():
    rng = np.random.default_rng(2)
    return np.abs(rng.normal(20, 5, size=2 * 24 * 3600 * SLOW_FS))


def signature(array) -> dict:
    """Compact, diagnostic fingerprint of an array."""
    array = np.asarray(array)
    flat = array.astype(float).ravel()
    digest = hashlib.sha256(np.round(flat, 9).tobytes()).hexdigest()

    finite = flat[np.isfinite(flat)]
    return {
        "shape": list(array.shape),
        "sha256": digest,
        "n_finite": int(finite.size),
        "mean": float(finite.mean()) if finite.size else None,
        "std": float(finite.std()) if finite.size else None,
        "min": float(finite.min()) if finite.size else None,
        "max": float(finite.max()) if finite.size else None,
        "head": [round(float(v), 9) for v in flat[:6]],
        "tail": [round(float(v), 9) for v in flat[-6:]],
    }


# ----------------------------------------------------------------- driver

def main():
    if not EXTRACTION.exists():
        raise SystemExit(
            f"Reference implementation not found at {EXTRACTION}.\n"
            "This script only needs re-running when that file changes; the committed "
            "golden file is what the tests use."
        )

    spec = importlib.util.spec_from_file_location("extraction_preprocessing", EXTRACTION)
    ref = importlib.util.module_from_spec(spec)
    sys.modules["extraction_preprocessing"] = ref
    spec.loader.exec_module(ref)

    golden = {}

    df = ref._acc_to_df(acc_input(), TARGET_FS, "2026-03-01 08:00:00")
    golden["acc_to_df_values"] = signature(df.to_numpy())
    golden["acc_to_df_index"] = signature(df.index.view("int64"))

    imputed = ref._impute_missing(gappy_frame(), target_fs=SLOW_FS, max_gap_minutes=180.0)
    golden["impute_values"] = signature(imputed.to_numpy())
    golden["impute_index"] = signature(imputed.index.view("int64"))

    longest = ref._keep_longest_valid_segment(segmented_frame())
    golden["longest_values"] = signature(longest.to_numpy())
    golden["longest_index"] = signature(longest.index.view("int64"))

    trimmed = ref._drop_edge_days(multiday_frame(), "both")
    golden["edge_days_index"] = signature(trimmed.index.view("int64"))

    golden["enmo"] = signature(ref.compute_enmo(acc_input()))

    pa = ref.compute_daily_pa(enmo_input(), target_fs=SLOW_FS)
    golden["pa_mean"] = signature(pa["daily_pa_mean"])
    golden["pa_std"] = signature(pa["daily_pa_std"])
    golden["pa_tdpa"] = signature(pa["tdpa"])
    golden["pa_num_days"] = signature(np.array([pa["num_days"]]))

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(golden, indent=2, sort_keys=True), encoding="utf-8")

    print(f"wrote {OUT_PATH} ({OUT_PATH.stat().st_size / 1e3:.1f} kB)")
    for key, sig in sorted(golden.items()):
        print(f"  {key:24s} shape={sig['shape']} sha256={sig['sha256'][:12]}")


if __name__ == "__main__":
    main()
