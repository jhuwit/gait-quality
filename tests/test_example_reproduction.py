"""Check that this installation reproduces the committed reference outputs.

`examples/toy_wrist.csv.gz` is a 13-minute excerpt of a Mobilise-D TVS recording, and
`examples/expected/` holds what `pipelines.general` produced from it on the reference
machine (see examples/README.md). This test runs the documented command and diffs the
result, which is the check an external researcher runs to confirm their environment
gives our numbers.

Two kinds of assertion, deliberately separated:

    structure   bout boundaries and the exact set of windows -- compared exactly, because
                detection thresholds a classifier. A borderline window that flips class
                shifts a bout edge and changes that bout's median discretely; a tolerance
                on the numbers alone would hide it.
    values      the metrics themselves -- compared with a tolerance, because float32
                inference differs in the last bits across torch builds, BLAS backends and
                CPU vs GPU.

Nothing here skips: the input and the expected outputs are committed, and the weights are
too, so a missing file is a real failure rather than an environment gap.
"""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = REPO_ROOT / "examples"
INPUT = EXAMPLES / "toy_wrist.csv.gz"
EXPECTED = EXAMPLES / "expected"

# The documented command, minus --outdir: --device cpu because the reference outputs were
# generated on CPU, and a GPU run of the same build differs in the last float32 bits.
COMMAND = [sys.executable, "-m", "pipelines.general",
           "--input", str(INPUT), "--fs", "100", "--device", "cpu"]

# Metric agreement. Loose enough for a different BLAS or torch build, far tighter than any
# physically meaningful difference: 1e-4 relative on a 100 steps/min cadence is 0.01.
RTOL = 1e-4
ATOL = 1e-4

# Columns that identify a row rather than measure something. Compared exactly.
KEY_COLUMNS = {"timestamp", "bout_id", "start_sample", "n_windows", "duration_sec",
               "start_time", "recording", "device", "calibration_ok"}


@pytest.fixture(scope="module")
def produced(tmp_path_factory):
    """Run the documented command once; every test below reads its output."""
    outdir = tmp_path_factory.mktemp("example_run")

    assert INPUT.exists(), f"{INPUT} is committed and must be present"
    result = subprocess.run(COMMAND + ["--outdir", str(outdir)],
                            cwd=REPO_ROOT, capture_output=True, text=True, timeout=1800)
    assert result.returncode == 0, (
        f"pipelines.general failed (exit {result.returncode}).\n"
        f"--- stdout ---\n{result.stdout}\n--- stderr ---\n{result.stderr}"
    )
    return outdir


def _load(path: Path) -> pd.DataFrame:
    """Read a produced or expected CSV the same way, so dtypes cannot differ."""
    assert path.exists(), f"missing output: {path}"
    return pd.read_csv(path, dtype={"timestamp": str, "start_time": str})


def _compare(produced_df: pd.DataFrame, expected_df: pd.DataFrame, what: str):
    """Exact on identifying columns, tolerance on measured ones."""
    assert list(produced_df.columns) == list(expected_df.columns), (
        f"{what}: column set changed.\n"
        f"  produced: {list(produced_df.columns)}\n"
        f"  expected: {list(expected_df.columns)}"
    )
    assert len(produced_df) == len(expected_df), (
        f"{what}: {len(produced_df)} rows, expected {len(expected_df)}. Detection found a "
        f"different amount of walking, so the metrics below are not comparable row by row."
    )

    for column in expected_df.columns:
        got, want = produced_df[column], expected_df[column]

        if column in KEY_COLUMNS or want.dtype == object:
            mismatches = got.astype(str).to_numpy() != want.astype(str).to_numpy()
            assert not mismatches.any(), (
                f"{what}: {column} differs in {int(mismatches.sum())} row(s), and this "
                f"column identifies the row rather than measuring it -- the pipeline "
                f"selected different data, it did not merely compute it differently.\n"
                f"  first mismatch at row {int(np.argmax(mismatches))}: "
                f"got {got.iloc[int(np.argmax(mismatches))]!r}, "
                f"expected {want.iloc[int(np.argmax(mismatches))]!r}"
            )
            continue

        got_values = pd.to_numeric(got, errors="coerce").to_numpy(dtype=float)
        want_values = pd.to_numeric(want, errors="coerce").to_numpy(dtype=float)

        close = np.isclose(got_values, want_values, rtol=RTOL, atol=ATOL, equal_nan=True)
        if close.all():
            continue

        bad = np.where(~close)[0]
        deltas = np.abs(got_values[bad] - want_values[bad])
        worst = bad[int(np.argmax(deltas))]
        pytest.fail(
            f"{what}: {column} differs in {len(bad)}/{len(close)} row(s) beyond "
            f"rtol={RTOL} atol={ATOL}. Largest at row {worst}: got {got_values[worst]!r}, "
            f"expected {want_values[worst]!r} (delta {deltas.max():.3g}).\n"
            f"A difference this size is not float noise -- check the max_mu values in "
            f"pipelines/config.yaml and the checkpoints in weights/ against "
            f"examples/README.md."
        )


def test_windows_match(produced):
    """Per-window metrics, and the exact set of windows they were computed on."""
    _compare(_load(produced / "toy_wrist_windows.csv"),
             _load(EXPECTED / "toy_wrist_windows.csv"), "windows")


def test_bouts_match(produced):
    """Bout boundaries (exact) and their median metrics (tolerance)."""
    _compare(_load(produced / "toy_wrist_bouts.csv"),
             _load(EXPECTED / "toy_wrist_bouts.csv"), "bouts")


def test_summary_matches(produced):
    _compare(_load(produced / "summary.csv"), _load(EXPECTED / "summary.csv"), "summary")


def test_expected_outputs_are_self_consistent():
    """The committed reference files must agree with each other.

    Cheap, and independent of the pipeline run: if someone regenerates one file and
    forgets the others, the three tests above would all still pass against a set of
    outputs that never came from the same run.
    """
    windows = _load(EXPECTED / "toy_wrist_windows.csv")
    bouts = _load(EXPECTED / "toy_wrist_bouts.csv")
    summary = _load(EXPECTED / "summary.csv")

    assert list(bouts["bout_id"]) == sorted(windows["bout_id"].unique())
    assert list(bouts["n_windows"]) == list(
        windows.groupby("bout_id").size().reindex(bouts["bout_id"]))
    assert int(summary.loc[0, "n_bouts"]) == len(bouts)
    assert int(summary.loc[0, "n_walking_windows"]) == len(windows)
    assert np.isclose(summary.loc[0, "gait_speed_m_s_median"],
                      windows["gait_speed_m_s"].median(), rtol=RTOL, atol=ATOL)
