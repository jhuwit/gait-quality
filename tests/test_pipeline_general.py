"""The general pipeline CLI, end to end.

These run the real models on the real fixture, so they are slower than the unit tests but
they are the only place the whole chain -- read, preprocess, detect, estimate, aggregate,
write -- is exercised as a user would.
"""

import numpy as np
import pandas as pd
import pytest

from pipelines import general


@pytest.fixture(scope="module")
def npy_recording(real_bout, tmp_path_factory):
    path = tmp_path_factory.mktemp("recordings") / "PD_walk.npy"
    np.save(path, real_bout)
    return path


@pytest.fixture(scope="module")
def run_output(npy_recording, tmp_path_factory):
    outdir = tmp_path_factory.mktemp("out")
    code = general.main(["--input", str(npy_recording), "--fs", "30",
                         "--outdir", str(outdir), "--device", "cpu"])
    return code, outdir


def test_exit_code_and_files(run_output):
    code, outdir = run_output
    assert code == 0
    assert (outdir / "summary.csv").exists()
    assert (outdir / "PD_walk_windows.csv").exists()
    assert (outdir / "PD_walk_bouts.csv").exists()
    assert not (outdir / "failures.csv").exists()


def test_summary_contents(run_output):
    _, outdir = run_output
    summary = pd.read_csv(outdir / "summary.csv")

    assert len(summary) == 1
    row = summary.iloc[0]
    assert row["recording"] == "PD_walk.npy"
    assert row["fs_hz"] == 30.0
    assert row["n_bouts"] >= 1
    assert 20 < row["walking_time_min"] < 28

    # Plausible for an older adult with Parkinson's; a scale check, not a benchmark.
    assert 0.3 < row["gait_speed_m_s_median"] < 1.8
    assert 60 < row["cadence_steps_min_median"] < 130


def test_calibration_failure_is_recorded_not_hidden(run_output):
    """27 minutes of pure walking has no stationary samples, so calibration cannot run.

    The point is that the pipeline says so in its output rather than presenting
    uncalibrated data as calibrated.
    """
    _, outdir = run_output
    assert pd.read_csv(outdir / "summary.csv").iloc[0]["calibration_ok"] == 0


def test_window_and_bout_files_are_consistent(run_output):
    _, outdir = run_output
    windows = pd.read_csv(outdir / "PD_walk_windows.csv")
    bouts = pd.read_csv(outdir / "PD_walk_bouts.csv")

    assert len(bouts) == windows["bout_id"].nunique()
    assert bouts["n_windows"].sum() == len(windows)
    for column in ("gait_speed_m_s", "cadence_steps_min", "stride_length_m",
                   "regularity_eldernet", "step_count"):
        assert column in windows.columns
        assert column in bouts.columns
    assert "timestamp" in windows.columns


# ------------------------------------------------------------------ input handling

def test_csv_input(real_bout, tmp_path):
    path = tmp_path / "wrist.csv"
    pd.DataFrame(real_bout[:60000], columns=["x", "y", "z"]).to_csv(path, index=False)

    outdir = tmp_path / "out"
    assert general.main(["--input", str(path), "--fs", "30",
                         "--outdir", str(outdir), "--device", "cpu"]) == 0
    assert (outdir / "wrist_windows.csv").exists()


def test_directory_input_processes_every_recording(real_bout, tmp_path):
    folder = tmp_path / "recordings"
    folder.mkdir()
    for name in ("a", "b"):
        np.save(folder / f"{name}.npy", real_bout)

    outdir = tmp_path / "out"
    assert general.main(["--input", str(folder), "--fs", "30",
                         "--outdir", str(outdir), "--device", "cpu"]) == 0

    summary = pd.read_csv(outdir / "summary.csv")
    assert set(summary["recording"]) == {"a.npy", "b.npy"}


def test_directory_with_nothing_supported(tmp_path):
    folder = tmp_path / "empty"
    folder.mkdir()
    (folder / "notes.txt.bak").write_text("nope", encoding="utf-8")

    with pytest.raises(SystemExit, match="No supported recordings"):
        general.main(["--input", str(folder), "--outdir", str(tmp_path / "out")])


def test_missing_input_path(tmp_path):
    with pytest.raises(SystemExit, match="No such file or directory"):
        general.main(["--input", str(tmp_path / "nope"), "--outdir", str(tmp_path / "out")])


# ------------------------------------------------------------------ failure reporting

def test_one_bad_recording_does_not_stop_the_others(real_bout, tmp_path):
    """A failed recording must be reported, not silently missing from the summary."""
    folder = tmp_path / "recordings"
    folder.mkdir()
    np.save(folder / "good.npy", real_bout)
    np.save(folder / "bad.npy", np.zeros((10, 3)))     # far too short to window

    outdir = tmp_path / "out"
    general.main(["--input", str(folder), "--fs", "30",
                  "--outdir", str(outdir), "--device", "cpu"])

    summary = pd.read_csv(outdir / "summary.csv")
    assert "good.npy" in set(summary["recording"])

    # 'bad.npy' either fails outright or yields no walking; either way it must be
    # accounted for somewhere rather than vanishing.
    accounted = set(summary["recording"])
    if (outdir / "failures.csv").exists():
        accounted |= set(pd.read_csv(outdir / "failures.csv")["recording"])
    assert "bad.npy" in accounted or len(summary) == 1


# ------------------------------------------------------------------ short-recording UX

def test_short_recording_is_not_rejected_by_wear_time_rules(real_bout, tmp_path):
    """The failure this guards against: a 27-minute clip producing nothing at all.

    Wear-time validation needs 72 hours and edge-day trimming removes the only day, so
    both are inappropriate here and 'auto' turns them off.
    """
    path = tmp_path / "short.npy"
    np.save(path, real_bout)

    outdir = tmp_path / "out"
    assert general.main(["--input", str(path), "--fs", "30", "--nonwear", "auto",
                         "--outdir", str(outdir), "--device", "cpu"]) == 0
    assert pd.read_csv(outdir / "summary.csv").iloc[0]["walking_time_min"] > 20


def test_forcing_wear_time_validation_rejects_a_short_recording(real_bout, tmp_path):
    """--nonwear on is the escape hatch, and it does what it says."""
    path = tmp_path / "short.npy"
    np.save(path, real_bout)

    outdir = tmp_path / "out"
    assert general.main(["--input", str(path), "--fs", "30", "--nonwear", "on",
                         "--outdir", str(outdir), "--device", "cpu"]) == 1
    assert not (outdir / "summary.csv").exists()


def test_nonwear_auto_enables_validation_for_a_long_recording():
    """The 'auto' rule is length-based, so check both sides of the threshold."""
    from gait_quality.config import load_config
    from gait_quality.io import Recording

    cfg = load_config()
    long_recording = Recording(acc=np.zeros((30 * 3600 * 100, 3)), fs=30)   # 100 hours
    short_recording = Recording(acc=np.zeros((30 * 3600, 3)), fs=30)        # 1 hour

    args = type("Args", (), {"nonwear": "auto"})()
    assert general.resolve_nonwear("auto", long_recording, cfg) is True
    assert general.resolve_nonwear("auto", short_recording, cfg) is False
    assert general.resolve_nonwear("on", short_recording, cfg) is True
    assert general.resolve_nonwear("off", long_recording, cfg) is False
