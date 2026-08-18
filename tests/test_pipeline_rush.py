"""The RUSH pipeline's study-specific parts: identity, discovery, resumability.

The science is covered by the core's tests; what is unique here is everything that
encodes RUSH conventions, and the resumability that lets a run over 1500 recordings be
interrupted. None of it needs RUSH data.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pipelines import rush


# ------------------------------------------------------------------ subject identity

@pytest.mark.parametrize("filename,expected", [
    # Axivity, year and month in the filename
    ("2020_03_23002_10262879_03_02212020.cwa.gz", "10262879_03"),
    ("2021_11_22995_00130005_05_11232021.cwa", "00130005_05"),
    # Axivity, year and month carried by the parent directories
    ("22995_10178274_00_08222024.cwa.gz", "10178274_00"),
    ("32913_68674694_04_08112022.cwa.gz", "68674694_04"),
    # GENEActiv, leading zeros stripped to match the legacy .mat route
    ("00582981-00-01162018_left wrist_serial.bin", "582981_0"),
    ("00046112-00.bin.gz", "46112_0"),
])
def test_subject_ids_are_parsed(filename, expected):
    assert rush.parse_subject_id(filename) == expected


@pytest.mark.parametrize("filename,expected", [
    # Stray whitespace inside the name, seen in a real delivery batch
    ("26876_ 53161629_03_07282021.cwa.gz", "53161629_03"),
    # Windows duplicate suffix
    ("32621_93920166_01_08102021 (1).cwa.gz", "93920166_01"),
    ("32621_93920166_01_08102021 (12).cwa.gz", "93920166_01"),
])
def test_delivery_quirks_are_normalised(filename, expected):
    assert rush.parse_subject_id(filename) == expected


@pytest.mark.parametrize("filename", [
    "woodie_test.cwa",                       # not a participant recording
    "15656453_left wrist_x.bin",             # missing the follow-up segment
    "notes.mat",
])
def test_unrecognised_names_are_skipped(filename):
    assert rush.parse_subject_id(filename) is None


def test_geneactive_projid_of_the_wrong_length_is_rejected():
    """A 7-digit ID is a typo made at download time, not a subject.

    The missing digit cannot be reconstructed, and the correctly named sibling recording
    is normally present, so rejecting this one lets the good one through instead of
    inventing a subject.
    """
    assert rush.parse_subject_id("5731163-00-01162018_left wrist.bin") is None
    assert rush.parse_subject_id("57311163-00-01162018_left wrist.bin") == "57311163_0"


# ------------------------------------------------------------------ file discovery

def test_recordings_are_found_recursively(tmp_path):
    (tmp_path / "2020" / "03").mkdir(parents=True)
    good = tmp_path / "2020" / "03" / "23002_10262879_03_02212020.cwa.gz"
    good.write_bytes(b"")
    (tmp_path / "2020" / "03" / "notes.txt").write_text("x", encoding="utf-8")

    assert rush.list_recordings(tmp_path) == [good]


@pytest.mark.parametrize("name", ["x_UpSideDown.mat", "x_WearTime.mat",
                                  "recording_info.mat", "Temp.mat"])
def test_known_non_data_files_are_excluded(tmp_path, name):
    (tmp_path / name).write_bytes(b"")
    assert rush.list_recordings(tmp_path) == []


@pytest.mark.parametrize("folder", ["doubles", "old", "old2", "backup", "deleted",
                                    "duplicate", "small_amount_data"])
def test_superseded_folders_are_excluded(tmp_path, folder):
    """These hold earlier or duplicate copies; processing them double-counts subjects."""
    (tmp_path / folder).mkdir()
    (tmp_path / folder / "23002_10262879_03_02212020.cwa.gz").write_bytes(b"")
    assert rush.list_recordings(tmp_path) == []


def test_a_recording_is_listed_once_even_if_two_patterns_match(tmp_path):
    (tmp_path / "23002_10262879_03_02212020.cwa.gz").write_bytes(b"")
    assert len(rush.list_recordings(tmp_path)) == 1


# ------------------------------------------------------------------ resumability

def test_done_and_failed_markers_live_under_state(tmp_path):
    assert rush.done_marker(tmp_path, "123_0").parent.name == "_state"
    assert rush.failed_marker(tmp_path, "123_0").parent.name == "_state"


def test_failure_is_recorded_with_its_error(tmp_path):
    rush.record_failure(tmp_path, "123_0", "ValueError: bad file")

    recorded = json.loads(rush.failed_marker(tmp_path, "123_0").read_text(encoding="utf-8"))
    assert recorded["subject_id"] == "123_0"
    assert "ValueError" in recorded["error"]


def test_a_completed_subject_is_skipped_on_the_next_run(tmp_path, monkeypatch):
    """Resumability is the point: a 1500-recording run must survive interruption."""
    data = tmp_path / "data"
    data.mkdir()
    (data / "23002_10262879_03_02212020.cwa.gz").write_bytes(b"")
    outdir = tmp_path / "out"

    processed = []

    def fake_process(path, subject_id, *args, **kwargs):
        processed.append(subject_id)
        return {"subject_id": subject_id}

    monkeypatch.setattr(rush, "process_subject", fake_process)
    monkeypatch.setattr(rush, "build_model", lambda *a, **k: None)

    argv = ["--data-path", str(data), "--outdir", str(outdir), "--device", "cpu"]
    rush.main(argv)
    assert processed == ["10262879_03"]

    rush.main(argv)                       # second run: already done
    assert processed == ["10262879_03"]

    rush.main(argv + ["--force"])         # forced: processed again
    assert processed == ["10262879_03", "10262879_03"]


def test_a_failed_subject_is_not_retried_unless_asked(tmp_path, monkeypatch):
    """A poison file must not be replayed forever by every resumed run."""
    data = tmp_path / "data"
    data.mkdir()
    (data / "23002_10262879_03_02212020.cwa.gz").write_bytes(b"")
    outdir = tmp_path / "out"

    attempts = []

    def failing(path, subject_id, *args, **kwargs):
        attempts.append(subject_id)
        raise ValueError("corrupt recording")

    monkeypatch.setattr(rush, "process_subject", failing)
    monkeypatch.setattr(rush, "build_model", lambda *a, **k: None)

    argv = ["--data-path", str(data), "--outdir", str(outdir), "--device", "cpu"]
    rush.main(argv)
    assert len(attempts) == 1
    assert rush.failed_marker(outdir, "10262879_03").exists()

    rush.main(argv)                          # not retried
    assert len(attempts) == 1

    rush.main(argv + ["--retry-failed"])     # explicitly retried
    assert len(attempts) == 2


def test_a_successful_retry_clears_the_failure_marker(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    (data / "23002_10262879_03_02212020.cwa.gz").write_bytes(b"")
    outdir = tmp_path / "out"
    rush.record_failure(outdir, "10262879_03", "ValueError: transient")

    monkeypatch.setattr(rush, "process_subject",
                        lambda path, sid, *a, **k: {"subject_id": sid})
    monkeypatch.setattr(rush, "build_model", lambda *a, **k: None)

    rush.main(["--data-path", str(data), "--outdir", str(outdir),
               "--device", "cpu", "--retry-failed"])

    assert not rush.failed_marker(outdir, "10262879_03").exists()
    assert rush.done_marker(outdir, "10262879_03").exists()


def test_summary_is_written_incrementally(tmp_path, monkeypatch):
    """A long run must not be all-or-nothing."""
    data = tmp_path / "data"
    data.mkdir()
    for i in range(3):
        (data / f"2300{i}_1026287{i}_03_02212020.cwa.gz").write_bytes(b"")
    outdir = tmp_path / "out"

    monkeypatch.setattr(rush, "process_subject",
                        lambda path, sid, *a, **k: {"subject_id": sid, "n_bouts": 1})
    monkeypatch.setattr(rush, "build_model", lambda *a, **k: None)

    rush.main(["--data-path", str(data), "--outdir", str(outdir), "--device", "cpu"])

    summary = pd.read_csv(outdir / "subject_summary.csv")
    assert len(summary) == 3


# ------------------------------------------------------------------ outputs

def test_daily_pa_is_written_with_a_tdpa_column(tmp_path):
    daily_pa = {"num_days": 3,
                "daily_pa_mean": np.array([10.0, 11.0, 12.0]),
                "daily_pa_std": np.array([1.0, 1.1, 1.2]),
                "tdpa": np.array([100.0, 110.0])}      # one short, as happens in practice

    rush._write_daily_pa(tmp_path, "123_0", daily_pa)

    frame = pd.read_csv(tmp_path / "daily_pa" / "123_0.csv")
    assert len(frame) == 3
    assert frame["tdpa"].isna().sum() == 1


def test_no_daily_pa_file_for_a_sub_day_recording(tmp_path):
    rush._write_daily_pa(tmp_path, "123_0", {"num_days": 0, "daily_pa_mean": np.array([]),
                                             "daily_pa_std": np.array([]),
                                             "tdpa": np.array([])})
    assert not (tmp_path / "daily_pa").exists()


# ------------------------------------------------------------------ regressions

def test_an_excluded_subject_still_gets_a_bouts_file(tmp_path, monkeypatch):
    """'Marked done' must always imply 'has an output file'.

    A subject failing wear-time validation is a legitimate outcome, not an error, so it is
    marked done -- but downstream code should never have to tell absent from empty.
    """
    from gait_quality.config import load_config
    from gait_quality.io import Recording

    monkeypatch.setattr(rush, "read_recording",
                        lambda *a, **k: Recording(acc=np.zeros((3000, 3)), fs=30))
    monkeypatch.setattr(rush.preprocessing, "preprocess", lambda *a, **k: None)

    summary = rush.process_subject(Path("x.cwa"), "123_0", {}, load_config(),
                                   "cpu", tmp_path)

    assert summary["excluded"] == "insufficient_wear_time"
    bouts = pd.read_csv(tmp_path / "bouts" / "123_0.csv")
    assert bouts.empty
    assert "gait_speed_m_s" in bouts.columns


def test_done_marker_survives_a_missing_state_directory(tmp_path):
    """A long run must not lose a completed subject if _state is removed mid-flight."""
    rush.mark_done(tmp_path, "123_0")
    assert rush.done_marker(tmp_path, "123_0").exists()

    import shutil
    shutil.rmtree(tmp_path / "_state")
    rush.mark_done(tmp_path, "123_0")            # must recreate rather than raise
    assert rush.done_marker(tmp_path, "123_0").exists()
