"""Read an accelerometer recording from whatever the device wrote.

Everything downstream consumes one shape:

    Recording(acc=(N, 3) in units of g, fs=Hz, start_time=str, device=str, source=Path)

That contract is the whole point. Supporting a new device means adding a reader that
returns a Recording -- nothing in preprocessing, detection or quality estimation changes.

Supported inputs
----------------
    .cwa  .cwa.gz     Axivity AX3/AX6      via actipy (true sample rate from the file)
    .gt3x .gt3x.gz    ActiGraph            via actipy
    .bin  .bin.gz     GENEActiv            via actipy
    .mat              RUSH MATLAB exports  layout detected from file contents
    .npy              raw (N, 3) array     caller supplies fs
    .csv  .csv.gz     x,y,z columns        caller supplies fs unless a time column exists

The device binaries are decoded by actipy, which shells out to a Java parser -- a JRE must
be on PATH for those three formats. The array formats have no such requirement.

Units
-----
The models were trained on gravity-calibrated tri-axial wrist acceleration in *g*. A
recording at rest has magnitude near 1.0. Passing m/s^2 produces plausible but wrong
predictions with no error anywhere in the pipeline, so every reader checks the magnitude
and warns loudly when it looks wrong. It warns rather than raises because an uncalibrated
or oddly-oriented recording can legitimately sit outside the range.
"""

from __future__ import annotations

import gzip
import logging
import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

# Suffix (after any .gz is stripped) -> device name. Order matters only for the error text.
ACTIPY_DEVICES = {".cwa": "Axivity", ".gt3x": "ActiGraph", ".bin": "GENEActiv"}
ARRAY_SUFFIXES = {".npy", ".csv", ".txt"}
MATLAB_SUFFIXES = {".mat"}
SUPPORTED_SUFFIXES = sorted(set(ACTIPY_DEVICES) | ARRAY_SUFFIXES | MATLAB_SUFFIXES)

# A wrist recording in g averages near 1.0; in m/s^2 it would sit near 9.8.
PLAUSIBLE_G_RANGE = (0.5, 2.0)

DEFAULT_START_TIME = "2000-01-01 00:00:00"

# Axivity .mat exports carry no sample rate. RUSH recorded at 50 Hz and both previous
# implementations hardcoded that, silently. Kept as a default for parity, but warned
# about, and overridable with fs=.
AXIVITY_MAT_ASSUMED_FS = 50.0


@dataclass
class Recording:
    """One accelerometer recording, in the units and layout the models expect."""

    acc: np.ndarray
    fs: float
    start_time: str = DEFAULT_START_TIME
    device: str = "unknown"
    source: Path | None = None
    info: dict = field(default_factory=dict)

    def __post_init__(self):
        self.acc = np.asarray(self.acc, dtype=float)
        if self.acc.ndim != 2 or self.acc.shape[1] != 3:
            raise ValueError(
                f"acc must be (N, 3); got {self.acc.shape}. If your array is (3, N), "
                f"transpose it before constructing a Recording."
            )
        if len(self.acc) == 0:
            raise ValueError("acc is empty")

        self.fs = float(self.fs)
        if not np.isfinite(self.fs) or self.fs <= 0:
            raise ValueError(f"fs must be a positive finite number; got {self.fs!r}")

        self._warn_if_units_look_wrong()

    @property
    def duration_sec(self) -> float:
        return len(self.acc) / self.fs

    def _warn_if_units_look_wrong(self):
        finite = self.acc[np.isfinite(self.acc).all(axis=1)]
        if len(finite) == 0:
            logger.warning("%s: every sample is NaN or inf", self.source or "recording")
            return

        median = float(np.median(np.linalg.norm(finite, axis=1)))
        low, high = PLAUSIBLE_G_RANGE
        if not (low < median < high):
            hint = ""
            if 5 < median < 15:
                hint = " That is close to 9.81, so this is probably m/s^2 -- divide by 9.81."
            logger.warning(
                "%s: median acceleration magnitude is %.3f, outside the %.1f-%.1f g range "
                "expected for a calibrated wrist recording.%s Predictions will be wrong "
                "without an error being raised.",
                self.source or "recording", median, low, high, hint,
            )

    def __repr__(self):
        return (f"Recording(device={self.device!r}, fs={self.fs:g} Hz, "
                f"n={len(self.acc)}, duration={self.duration_sec / 60:.1f} min, "
                f"start={self.start_time!r})")


def _split_suffix(path: Path):
    """Return the meaningful suffix, ignoring a trailing .gz. '.cwa.gz' -> '.cwa'."""
    suffixes = [s.lower() for s in path.suffixes]
    if suffixes and suffixes[-1] == ".gz":
        suffixes = suffixes[:-1]
    return suffixes[-1] if suffixes else ""


def read_recording(path, *, fs=None, start_time=None, device_hint=None) -> Recording:
    """Read any supported accelerometer file into a Recording.

    Args:
        path: File to read.
        fs: Sampling rate in Hz. Required for .npy, and for .csv without a time column.
            For device binaries the file's own rate is used and this is ignored.
        start_time: Recording start as a string. Read from the file where available.
        device_hint: 'Axivity' or 'GENEActiv', to disambiguate a .mat whose layout is
            unclear. Ignored for every other format.

    Raises:
        FileNotFoundError: path does not exist.
        ValueError: unsupported format, missing required fs, or unreadable contents.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"No such recording: {path}")

    suffix = _split_suffix(path)

    if suffix in ACTIPY_DEVICES:
        rec = _read_device_binary(path, suffix)
    elif suffix in ARRAY_SUFFIXES | MATLAB_SUFFIXES:
        # These readers use libraries that dispatch on the filename, so a .gz has to be
        # expanded first -- same treatment the device binaries get.
        with _maybe_decompressed(path) as readable:
            if suffix == ".npy":
                rec = _read_npy(readable, fs)
            elif suffix in {".csv", ".txt"}:
                rec = _read_csv(readable, fs)
            else:
                rec = _read_mat(readable, device_hint, fs)
        rec.source = path       # report the file the caller named, not the temp copy
    else:
        raise ValueError(
            f"Cannot read {path.name}: unsupported format {suffix or '(none)'}. "
            f"Supported: {', '.join(SUPPORTED_SUFFIXES)} (each also accepted .gz-compressed). "
            f"To add a format, write a reader returning a Recording and register it here."
        )

    if start_time is not None:
        rec.start_time = str(start_time)
    return rec


# ----------------------------------------------------------------------------------
# Device binaries -- actipy (requires a JRE on PATH)
# ----------------------------------------------------------------------------------

def _read_device_binary(path: Path, suffix: str) -> Recording:
    """Axivity .cwa / ActiGraph .gt3x / GENEActiv .bin, via actipy.

    Calibration, non-wear detection and resampling are all disabled here so that
    gait_quality.preprocessing applies them once, identically for every input format.
    """
    try:
        import actipy
    except ImportError as e:
        raise ValueError(
            f"Reading {path.name} needs actipy (pip install actipy)."
        ) from e

    device = ACTIPY_DEVICES[suffix]

    with _maybe_decompressed(path) as readable:
        try:
            df, info = actipy.reader.read_device(
                str(readable),
                calibrate_gravity=False,
                detect_nonwear=False,
                resample_hz=None,
                lowpass_hz=None,
                verbose=False,
            )
        except FileNotFoundError as e:
            # actipy shells out to java; a missing JRE surfaces as a missing executable.
            raise ValueError(
                f"Reading {device} files needs a Java runtime on PATH, which actipy uses "
                f"to decode {path.name}. Install a JRE, or convert the recording to .csv "
                f"or .npy first. Original error: {e}"
            ) from e

    if df is None or len(df) == 0 or not {"x", "y", "z"}.issubset(df.columns):
        raise ValueError(f"actipy returned no usable data for {path.name}")

    fs = info.get("SampleRate")
    if fs is None:
        raise ValueError(
            f"actipy reported no SampleRate for {path.name} (info keys: {sorted(info)}). "
            f"Refusing to guess -- a wrong rate silently corrupts every timestamp."
        )

    return Recording(
        acc=df[["x", "y", "z"]].to_numpy(dtype=float),
        fs=float(fs),
        start_time=_format_timestamp(df.index[0]),
        device=device,
        source=path,
        info=dict(info),
    )


class _maybe_decompressed:
    """Context manager yielding a path actipy can open, decompressing .gz if needed.

    actipy dispatches on file extension, so a .cwa.gz has to be expanded to a real .cwa
    before it will read it.
    """

    def __init__(self, path: Path):
        self.path = path
        self._tmpdir = None

    def __enter__(self) -> Path:
        if self.path.suffix.lower() != ".gz":
            return self.path
        self._tmpdir = tempfile.mkdtemp(prefix="gait_quality_")
        target = Path(self._tmpdir) / self.path.with_suffix("").name
        with gzip.open(self.path, "rb") as src, open(target, "wb") as dst:
            shutil.copyfileobj(src, dst)
        return target

    def __exit__(self, *exc):
        if self._tmpdir:
            shutil.rmtree(self._tmpdir, ignore_errors=True)
        return False


def _format_timestamp(ts) -> str:
    """Naive local-time string, matching what the .mat readers produce."""
    if getattr(ts, "tzinfo", None) is not None:
        ts = ts.tz_convert(None) if hasattr(ts, "tz_convert") else ts.replace(tzinfo=None)
    return ts.strftime("%Y-%m-%d %H:%M:%S")


# ----------------------------------------------------------------------------------
# Plain arrays
# ----------------------------------------------------------------------------------

def _require_fs(fs, path: Path, what: str) -> float:
    if fs is None:
        raise ValueError(
            f"{path.name} is {what} and carries no sampling rate. Pass fs=<Hz> "
            f"(read_recording(..., fs=100) or --fs on the command line)."
        )
    return float(fs)


def _read_npy(path: Path, fs) -> Recording:
    acc = np.load(path)
    if acc.ndim == 2 and acc.shape[0] == 3 and acc.shape[1] != 3:
        acc = acc.T  # (3, N) is a common export; (3, 3) stays ambiguous and is left alone
    return Recording(acc=acc, fs=_require_fs(fs, path, "a raw array"),
                     device="array", source=path)


def _looks_numeric(value) -> bool:
    try:
        float(str(value))
        return True
    except (TypeError, ValueError):
        return False


def _read_csv(path: Path, fs) -> Recording:
    import pandas as pd

    df = pd.read_csv(path)

    # pandas always treats row 0 as the header. In a genuinely headerless file that
    # silently eats the first sample, so detect all-numeric column names and re-read.
    if all(_looks_numeric(c) for c in df.columns):
        logger.info("%s: no header row detected; reading all rows as data.", path.name)
        df = pd.read_csv(path, header=None)
        df.columns = [f"col{i}" for i in range(df.shape[1])]

    columns = {str(c).strip().lower(): c for c in df.columns}

    axes = [columns.get(a) for a in ("x", "y", "z")]
    if all(axes):
        acc = df[axes].to_numpy(dtype=float)
    elif df.shape[1] >= 3:
        # Headerless or oddly named: fall back to the last three columns, which is the
        # usual layout when a time column comes first.
        acc = df.iloc[:, -3:].to_numpy(dtype=float)
        logger.warning(
            "%s: no x/y/z columns found; using the last three (%s) as the axes.",
            path.name, list(df.columns[-3:]),
        )
    else:
        raise ValueError(
            f"{path.name} has {df.shape[1]} column(s); need at least 3 (x, y, z)."
        )

    start_time = DEFAULT_START_TIME
    time_column = next((columns[c] for c in ("time", "timestamp", "datetime")
                        if c in columns), None)
    if time_column is not None:
        times = pd.to_datetime(df[time_column], errors="coerce")
        valid = times.dropna()
        if len(valid) >= 2:
            # First *parseable* timestamp: an unparseable leading row must not become NaT.
            start_time = _format_timestamp(valid.iloc[0])
            if fs is None:
                # Median spacing is robust to a few duplicated or dropped timestamps.
                step = float(np.median(
                    np.diff(valid.to_numpy()).astype("timedelta64[ns]").astype(float)))
                if step > 0:
                    fs = 1e9 / step
                    logger.info("%s: inferred fs=%.4g Hz from %r.", path.name, fs, time_column)
                else:
                    logger.warning(
                        "%s: timestamps in %r are not increasing (median step %.0f ns); "
                        "cannot infer fs.", path.name, time_column, step)
        elif len(valid) == 1:
            start_time = _format_timestamp(valid.iloc[0])

    return Recording(acc=acc, fs=_require_fs(fs, path, "a CSV without usable timestamps"),
                     start_time=start_time, device="array", source=path)


# ----------------------------------------------------------------------------------
# MATLAB exports
# ----------------------------------------------------------------------------------

def _loadmat(path: Path):
    """Load a .mat of either vintage: v5 via scipy, v7.3 (HDF5) via mat73."""
    import scipy.io as sio
    from scipy.io.matlab import mat_struct

    def to_dict(obj):
        return {k: to_dict(v) if isinstance(v, mat_struct) else v
                for k, v in obj.__dict__.items()}

    try:
        data = sio.loadmat(str(path), struct_as_record=False, squeeze_me=True)
    except NotImplementedError:
        import mat73
        return mat73.loadmat(str(path))

    return {k: to_dict(v) if isinstance(v, mat_struct) else v for k, v in data.items()}


def _read_mat(path: Path, device_hint, fs=None) -> Recording:
    """RUSH MATLAB exports. The layout is detected from the file, not the filename.

    Two layouts exist and they are distinguishable by their top-level key, so the caller
    does not have to know which device produced the file. device_hint only breaks ties.
    """
    data = _loadmat(path)
    if data is None:
        raise ValueError(f"Could not read {path.name} as a MATLAB file")

    has_axivity = "New_Data" in data
    has_geneactive = "values" in data

    if has_axivity and has_geneactive:
        if device_hint not in ("Axivity", "GENEActiv"):
            raise ValueError(
                f"{path.name} contains both 'New_Data' (Axivity) and 'values' "
                f"(GENEActiv). Pass device_hint='Axivity' or 'GENEActiv'."
            )
        has_axivity = device_hint == "Axivity"

    if has_axivity:
        return _read_axivity_mat(data, path, fs)
    if has_geneactive:
        return _read_geneactive_mat(data, path, fs)

    raise ValueError(
        f"{path.name} is not a recognised export: expected a 'New_Data' array (Axivity) "
        f"or a 'values' struct (GENEActiv), found {sorted(k for k in data if not k.startswith('__'))}."
    )


def _read_axivity_mat(data, path: Path, fs=None) -> Recording:
    acc = np.asarray(data["New_Data"], dtype=float)

    # Start time lives in a companion _info file, either beside the recording or in a
    # sibling info/ directory.
    info_name = path.stem + "_info" + path.suffix
    candidates = [path.with_name(info_name), path.parent.parent / "info" / info_name]
    info_path = next((c for c in candidates if c.exists()), None)

    start_time = DEFAULT_START_TIME
    if info_path is None:
        logger.warning(
            "%s: no companion info file (looked in %s); start time defaults to %s, so "
            "absolute timestamps and per-day summaries will be wrong.",
            path.name, [str(c) for c in candidates], DEFAULT_START_TIME,
        )
    else:
        start_time = _extract_axivity_start_time(_loadmat(info_path), info_path)

    if fs is None:
        fs = AXIVITY_MAT_ASSUMED_FS
        logger.warning(
            "%s: Axivity .mat exports carry no sampling rate; assuming %.0f Hz. If this "
            "recording used a different rate, pass fs= -- every timestamp and duration "
            "depends on it.", path.name, AXIVITY_MAT_ASSUMED_FS,
        )
    return Recording(acc=acc, fs=fs, start_time=start_time,
                     device="Axivity", source=path)


def _extract_axivity_start_time(info, info_path: Path) -> str:
    try:
        file_info = info["fileinfo"]
        if isinstance(file_info, np.ndarray) and file_info.shape == (1, 1):
            file_info = file_info[0, 0]
        start = file_info["start"] if isinstance(file_info, dict) else file_info.start
        if isinstance(start, np.ndarray) and start.shape == (1, 1):
            start = start[0, 0]
        value = start["str"] if isinstance(start, dict) else start.str
        if isinstance(value, (np.ndarray, list)):
            value = value[0]
        if isinstance(value, np.ndarray):
            value = value.item()
        return str(value)
    except Exception as e:
        logger.warning("%s: could not parse a start time (%s); using %s.",
                       info_path.name, e, DEFAULT_START_TIME)
        return DEFAULT_START_TIME


def _read_geneactive_mat(data, path: Path, fs=None) -> Recording:
    import re

    values = data["values"]
    if isinstance(values, np.ndarray) and values.shape == (1, 1):
        values = values[0, 0]

    if isinstance(values, dict):
        acc, fs_field, header = values["acc"], values["sampFreq"], values["header"]
    else:
        acc, fs_field, header = values.acc, values.sampFreq, values.header

    acc = np.asarray(acc, dtype=float)
    file_fs = float(fs_field.item()) if isinstance(fs_field, (np.ndarray, np.generic)) \
        else float(fs_field)
    if fs is not None and float(fs) != file_fs:
        logger.warning("%s: using fs=%g as given, overriding the %g Hz in the file.",
                       path.name, float(fs), file_fs)
    fs = float(fs) if fs is not None else file_fs

    header_text = ("".join(str(h) for h in header)
                   if isinstance(header, (list, np.ndarray)) else str(header))
    match = re.search(r"Start Time:(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})", header_text)
    if match:
        start_time = match.group(1)
    else:
        start_time = DEFAULT_START_TIME
        logger.warning("%s: no 'Start Time:' in the GENEActiv header; using %s.",
                       path.name, DEFAULT_START_TIME)

    return Recording(acc=acc, fs=fs, start_time=start_time,
                     device="GENEActiv", source=path)
