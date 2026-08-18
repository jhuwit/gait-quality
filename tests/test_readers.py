"""read_recording() -- the contract every device reader must satisfy.

The point of this module is that supporting a new device means adding a reader that
returns a Recording, and nothing downstream changes. These tests pin that contract and
the error messages, since a reader that fails unhelpfully is nearly as bad as one that
fails silently.

Real device binaries (.cwa/.gt3x/.bin) are not committed, so those paths are covered by
their error handling only.
"""

import logging

import numpy as np
import pytest

from gait_quality.io import Recording, read_recording, SUPPORTED_SUFFIXES


@pytest.fixture
def acc_array():
    """(N, 3) of plausible calibrated wrist data: gravity on one axis plus noise."""
    rng = np.random.default_rng(0)
    acc = rng.normal(0, 0.05, size=(3000, 3))
    acc[:, 1] += 1.0
    return acc


# ---------------------------------------------------------------- Recording contract

def test_recording_rejects_wrong_shape():
    with pytest.raises(ValueError, match=r"acc must be \(N, 3\)"):
        Recording(acc=np.zeros((3, 100)), fs=30)


def test_recording_rejects_empty():
    with pytest.raises(ValueError, match="empty"):
        Recording(acc=np.zeros((0, 3)), fs=30)


@pytest.mark.parametrize("fs", [0, -30, float("nan"), float("inf")])
def test_recording_rejects_bad_sampling_rate(fs):
    with pytest.raises(ValueError, match="positive finite"):
        Recording(acc=np.zeros((100, 3)), fs=fs)


def test_duration_is_derived_from_fs():
    rec = Recording(acc=np.zeros((3000, 3)), fs=30)
    assert rec.duration_sec == pytest.approx(100.0)


def test_units_warning_fires_for_m_per_s2(caplog, acc_array):
    """m/s^2 input is the classic silent failure -- it must at least be shouted about."""
    with caplog.at_level(logging.WARNING):
        Recording(acc=acc_array * 9.81, fs=30)
    assert "9.81" in caplog.text and "m/s^2" in caplog.text


def test_no_units_warning_for_g(caplog, acc_array):
    with caplog.at_level(logging.WARNING):
        Recording(acc=acc_array, fs=30)
    assert "magnitude" not in caplog.text


# ---------------------------------------------------------------- .npy

def test_npy_round_trip(tmp_path, acc_array):
    path = tmp_path / "wrist.npy"
    np.save(path, acc_array)

    rec = read_recording(path, fs=100)
    assert rec.acc.shape == acc_array.shape
    assert rec.fs == 100
    assert rec.device == "array"
    assert rec.source == path
    np.testing.assert_allclose(rec.acc, acc_array)


def test_npy_transposed_input_is_corrected(tmp_path, acc_array):
    path = tmp_path / "wrist.npy"
    np.save(path, acc_array.T)          # (3, N), a common export layout
    assert read_recording(path, fs=100).acc.shape == acc_array.shape


def test_npy_without_fs_is_an_error(tmp_path, acc_array):
    path = tmp_path / "wrist.npy"
    np.save(path, acc_array)
    with pytest.raises(ValueError, match="fs="):
        read_recording(path)


# ---------------------------------------------------------------- .csv

def _write_csv(path, acc, header="x,y,z", times=None):
    lines = [header]
    for i, row in enumerate(acc):
        prefix = f"{times[i]}," if times is not None else ""
        lines.append(prefix + ",".join(f"{v:.6f}" for v in row))
    path.write_text("\n".join(lines), encoding="utf-8")


def test_csv_round_trip(tmp_path, acc_array):
    path = tmp_path / "wrist.csv"
    _write_csv(path, acc_array)
    rec = read_recording(path, fs=50)
    assert rec.fs == 50
    np.testing.assert_allclose(rec.acc, acc_array, atol=1e-5)


def test_csv_column_order_follows_names_not_position(tmp_path, acc_array):
    """A z,y,x header must not be read positionally."""
    path = tmp_path / "wrist.csv"
    lines = ["z,y,x"] + [f"{r[2]:.6f},{r[1]:.6f},{r[0]:.6f}" for r in acc_array]
    path.write_text("\n".join(lines), encoding="utf-8")
    np.testing.assert_allclose(read_recording(path, fs=50).acc, acc_array, atol=1e-5)


def test_csv_infers_fs_and_start_time_from_timestamps(tmp_path, acc_array):
    import pandas as pd
    times = pd.date_range("2026-03-01 09:00:00", periods=len(acc_array), freq="10ms")
    path = tmp_path / "wrist.csv"
    _write_csv(path, acc_array, header="time,x,y,z", times=times.astype(str))

    rec = read_recording(path)          # no fs passed
    assert rec.fs == pytest.approx(100.0, rel=1e-6)
    assert rec.start_time == "2026-03-01 09:00:00"


def test_explicit_fs_overrides_inference(tmp_path, acc_array):
    import pandas as pd
    times = pd.date_range("2026-03-01 09:00:00", periods=len(acc_array), freq="10ms")
    path = tmp_path / "wrist.csv"
    _write_csv(path, acc_array, header="time,x,y,z", times=times.astype(str))
    assert read_recording(path, fs=64).fs == 64


def test_csv_with_too_few_columns(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("x,y\n1,2\n3,4\n", encoding="utf-8")
    with pytest.raises(ValueError, match="need at least 3"):
        read_recording(path, fs=30)


def test_headerless_csv_falls_back_to_last_three_columns(tmp_path, caplog, acc_array):
    path = tmp_path / "wrist.csv"
    _write_csv(path, acc_array, header="a,b,c")
    with caplog.at_level(logging.WARNING):
        rec = read_recording(path, fs=30)
    assert "last three" in caplog.text
    np.testing.assert_allclose(rec.acc, acc_array, atol=1e-5)


# ---------------------------------------------------------------- dispatch and errors

def test_unsupported_extension_lists_what_is_supported(tmp_path):
    path = tmp_path / "recording.xyz"
    path.write_text("nope", encoding="utf-8")
    with pytest.raises(ValueError) as excinfo:
        read_recording(path)
    message = str(excinfo.value)
    assert ".cwa" in message and ".npy" in message and ".mat" in message


def test_missing_file():
    with pytest.raises(FileNotFoundError):
        read_recording("definitely/not/here.cwa")


def test_supported_suffixes_are_exported():
    for expected in (".cwa", ".gt3x", ".bin", ".mat", ".npy", ".csv"):
        assert expected in SUPPORTED_SUFFIXES


@pytest.mark.parametrize("name,suffix", [
    ("rec.cwa.gz", ".cwa"), ("rec.bin.gz", ".bin"), ("rec.gt3x.gz", ".gt3x"),
    ("rec.cwa", ".cwa"), ("rec.CWA", ".cwa"), ("rec.npy", ".npy"),
])
def test_gz_and_case_are_stripped_when_dispatching(name, suffix):
    from gait_quality.io.readers import _split_suffix
    from pathlib import Path
    assert _split_suffix(Path(name)) == suffix


def test_mat_without_a_known_layout(tmp_path, acc_array):
    """A .mat that is neither RUSH layout must say so, and say what it looked for."""
    import scipy.io as sio
    path = tmp_path / "mystery.mat"
    sio.savemat(path, {"something_else": acc_array})

    with pytest.raises(ValueError) as excinfo:
        read_recording(path)
    message = str(excinfo.value)
    assert "New_Data" in message and "values" in message and "something_else" in message


def test_geneactive_mat_round_trip(tmp_path, acc_array):
    """The GENEActiv layout: a 'values' struct carrying acc, sampFreq and a text header."""
    import scipy.io as sio
    path = tmp_path / "geneactiv.mat"
    sio.savemat(path, {"values": {
        "acc": acc_array,
        "sampFreq": 40.0,
        "header": "Device Type:GENEActiv\nStart Time:2026-03-01 07:30:00:000\n",
    }})

    rec = read_recording(path)
    assert rec.device == "GENEActiv"
    assert rec.fs == 40.0
    assert rec.start_time == "2026-03-01 07:30:00"
    np.testing.assert_allclose(rec.acc, acc_array)


def test_axivity_mat_warns_about_the_assumed_sampling_rate(tmp_path, caplog, acc_array):
    """The 50 Hz assumption is the bug that silently corrupted timestamps -- warn loudly."""
    import scipy.io as sio
    path = tmp_path / "axivity.mat"
    sio.savemat(path, {"New_Data": acc_array})

    with caplog.at_level(logging.WARNING):
        rec = read_recording(path)
    assert rec.device == "Axivity"
    assert rec.fs == 50.0
    assert "assuming 50 Hz" in caplog.text
    assert "no companion info file" in caplog.text


# ---------------------------------------------------------------- regressions
# Each of these covers a defect found in council review of the first draft.

def test_fs_override_reaches_axivity_mat(tmp_path, acc_array):
    """The docs promised fs= would override the 50 Hz assumption; it was not wired up."""
    import scipy.io as sio
    path = tmp_path / "axivity.mat"
    sio.savemat(path, {"New_Data": acc_array})

    assert read_recording(path).fs == 50.0            # documented default
    assert read_recording(path, fs=100).fs == 100.0   # override actually applied


def test_fs_override_reaches_geneactive_mat(tmp_path, caplog, acc_array):
    import scipy.io as sio
    path = tmp_path / "geneactiv.mat"
    sio.savemat(path, {"values": {"acc": acc_array, "sampFreq": 40.0,
                                  "header": "Start Time:2026-03-01 07:30:00:000\n"}})

    assert read_recording(path).fs == 40.0
    with caplog.at_level(logging.WARNING):
        assert read_recording(path, fs=60).fs == 60.0
    assert "overriding" in caplog.text


@pytest.mark.parametrize("name", ["wrist.npy.gz", "wrist.csv.gz"])
def test_gzipped_array_formats_are_readable(tmp_path, acc_array, name):
    """The error text advertises .gz for every format; npy/mat/csv did not honour it."""
    import gzip, io
    path = tmp_path / name

    if name.endswith(".npy.gz"):
        buffer = io.BytesIO()
        np.save(buffer, acc_array)
        payload = buffer.getvalue()
    else:
        payload = ("x,y,z\n" + "\n".join(",".join(f"{v:.6f}" for v in row)
                                         for row in acc_array)).encode()

    with gzip.open(path, "wb") as f:
        f.write(payload)

    rec = read_recording(path, fs=30)
    assert rec.acc.shape == acc_array.shape
    np.testing.assert_allclose(rec.acc, acc_array, atol=1e-5)
    assert rec.source == path, "source must name the file the caller passed, not a temp copy"


def test_gzipped_mat_is_readable(tmp_path, acc_array):
    import gzip, io
    import scipy.io as sio

    buffer = io.BytesIO()
    sio.savemat(buffer, {"values": {"acc": acc_array, "sampFreq": 40.0,
                                    "header": "Start Time:2026-03-01 07:30:00:000\n"}})
    path = tmp_path / "geneactiv.mat.gz"
    with gzip.open(path, "wb") as f:
        f.write(buffer.getvalue())

    rec = read_recording(path)
    assert rec.device == "GENEActiv" and rec.fs == 40.0


def test_unparseable_leading_timestamp_does_not_become_the_start_time(tmp_path, acc_array):
    """A bad first row must not silently yield a NaT start time."""
    import pandas as pd
    times = pd.date_range("2026-03-01 09:00:00", periods=len(acc_array), freq="10ms")
    stamps = ["not-a-time"] + [str(t) for t in times[1:]]

    path = tmp_path / "wrist.csv"
    _write_csv(path, acc_array, header="time,x,y,z", times=stamps)

    rec = read_recording(path)
    assert rec.start_time == "2026-03-01 09:00:00.010000".split(".")[0]
    assert "NaT" not in rec.start_time
    assert rec.fs == pytest.approx(100.0, rel=1e-6)


def test_truly_headerless_csv_keeps_the_first_sample(tmp_path, acc_array):
    """pandas eats row 0 as a header; an all-numeric first row means there is no header."""
    path = tmp_path / "wrist.csv"
    path.write_text(
        "\n".join(",".join(f"{v:.6f}" for v in row) for row in acc_array),
        encoding="utf-8",
    )

    rec = read_recording(path, fs=30)
    assert len(rec.acc) == len(acc_array), "first sample was consumed as a header"
    np.testing.assert_allclose(rec.acc, acc_array, atol=1e-5)


def test_csv_with_no_parseable_timestamps_and_no_fs(tmp_path, acc_array):
    """Empty `valid` must fall through to the clear missing-fs error, not an IndexError."""
    path = tmp_path / "all_bad.csv"
    _write_csv(path, acc_array, header="time,x,y,z", times=["junk"] * len(acc_array))
    with pytest.raises(ValueError, match="without usable timestamps"):
        read_recording(path)


def test_csv_with_no_parseable_timestamps_but_explicit_fs(tmp_path, acc_array):
    path = tmp_path / "all_bad.csv"
    _write_csv(path, acc_array, header="time,x,y,z", times=["junk"] * len(acc_array))
    rec = read_recording(path, fs=30)
    assert "NaT" not in rec.start_time
    assert rec.fs == 30


def test_csv_with_a_single_parseable_timestamp(tmp_path, acc_array):
    """One valid stamp is enough for start_time, not enough to infer fs."""
    times = ["junk"] * len(acc_array)
    times[3] = "2026-05-05 12:00:00"
    path = tmp_path / "one_good.csv"
    _write_csv(path, acc_array, header="time,x,y,z", times=times)

    assert read_recording(path, fs=30).start_time == "2026-05-05 12:00:00"
    with pytest.raises(ValueError, match="fs="):
        read_recording(path)
