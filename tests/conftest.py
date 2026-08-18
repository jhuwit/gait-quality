"""Shared fixtures.

Availability tiers, so the suite is useful on a fresh clone and thorough on a machine
that has the data:

    synthetic_recording  always      no data needed
    real_bout            usually     committed fixture, or regenerated, else skip
    tvs_test_windows     sometimes   needs the parsed Mobilise-D dataset, else skip

Checkpoint-dependent tests deliberately do NOT skip: weights/ is committed, so a missing
checkpoint is a real failure, not an environment gap.
"""

import os
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
# RUSH/ is not a package and rush_pipeline.py imports utils as a top-level module, so it
# has to be importable by bare name -- same as running `python RUSH/rush_pipeline.py`.
sys.path.insert(0, str(REPO_ROOT / "RUSH"))

FIXTURE_DIR = Path(__file__).parent / "fixtures"

# Both paths can be overridden by environment variable. That is what CI uses to point at
# a mounted dataset, and what lets you check the fresh-clone experience without moving
# any data:
#     GAIT_TVS_TEST_DIR=/nonexistent GAIT_REAL_BOUT=/nonexistent pytest tests -q
REAL_BOUT_PATH = Path(os.environ.get("GAIT_REAL_BOUT", FIXTURE_DIR / "real_bout.npy"))
TVS_TEST_DIR = Path(os.environ.get(
    "GAIT_TVS_TEST_DIR",
    REPO_ROOT / "data_parsing" / "ten_seconds_windows_overlap_9sec_0.5nan_ratio" / "Test",
))

TARGET_FS = 30
WINDOW_LEN = 300


@pytest.fixture(scope="session", autouse=True)
def _run_from_repo_root():
    """Run the whole session from the repository root.

    Config values such as ``trained_model_path: weights/cadence_weights.pt`` are relative,
    and hydra.initialize (unlike @hydra.main) does not chdir, so they resolve against the
    working directory. Without this, `pytest tests` from any other directory fails on
    missing checkpoints.
    """
    prev = os.getcwd()
    os.chdir(REPO_ROOT)
    yield
    os.chdir(prev)


@pytest.fixture(scope="session")
def repo_root():
    return REPO_ROOT


@pytest.fixture(scope="session")
def synthetic_recording():
    """(N, 3) float64 at 30 Hz: quiet baseline with three gait-like segments.

    Deterministic. Not real gait -- the detector is entitled to reject it, so no test
    should assert that walking IS found here. Use it for shape/plumbing/preprocessing
    assertions only.
    """
    fs, minutes = TARGET_FS, 10
    rng = np.random.default_rng(42)
    n = fs * 60 * minutes
    t = np.arange(n) / fs

    acc = rng.normal(0, 0.02, size=(n, 3))
    acc[:, 1] += 1.0  # gravity on one axis

    for start_min, dur_s in [(1, 90), (4, 120), (7, 60)]:
        s = min(int(start_min * 60 * fs), n)
        e = min(s + int(dur_s * fs), n)
        seg = t[s:e]
        acc[s:e, 0] += 0.35 * np.sin(2 * np.pi * 0.9 * seg)
        acc[s:e, 1] += 0.25 * np.sin(2 * np.pi * 1.8 * seg + 0.4)
        acc[s:e, 2] += 0.20 * np.sin(2 * np.pi * 0.9 * seg + 1.1)
        acc[s:e] += rng.normal(0, 0.05, size=(e - s, 3))

    return acc


@pytest.fixture(scope="session")
def real_bout():
    """(48840, 3) float32 at 30 Hz: 27 min of real continuous walking, in g.

    Committed as tests/fixtures/real_bout.npy. If absent, regenerated from the parsed
    Mobilise-D dataset; if that is absent too, the test skips. See fixtures/README.md
    for why the file may or may not be committed.
    """
    if not REAL_BOUT_PATH.exists():
        if not TVS_TEST_DIR.exists():
            pytest.skip(
                f"{REAL_BOUT_PATH.name} not committed and the parsed dataset is absent "
                f"({TVS_TEST_DIR}) -- cannot regenerate it."
            )
        subprocess.run(
            [sys.executable, str(FIXTURE_DIR / "make_fixtures.py")],
            check=True, cwd=str(REPO_ROOT),
        )
        # make_fixtures.py always writes to FIXTURE_DIR, so regeneration cannot satisfy a
        # GAIT_REAL_BOUT override pointing elsewhere. Skip rather than FileNotFoundError.
        if not REAL_BOUT_PATH.exists():
            pytest.skip(
                f"Regenerated the fixture into {FIXTURE_DIR}, but GAIT_REAL_BOUT points "
                f"at {REAL_BOUT_PATH}, which does not exist. Unset the override or copy "
                f"the file there."
            )

    acc = np.load(REAL_BOUT_PATH)
    assert acc.ndim == 2 and acc.shape[1] == 3, f"unexpected fixture shape {acc.shape}"
    return acc


@pytest.fixture(scope="session")
def tvs_test_windows():
    """Parsed Mobilise-D TVS test set: (acc (N,3,300), labels dict, subjects).

    Every window is reference walking. Skips when the dataset has not been built.
    """
    if not TVS_TEST_DIR.exists():
        pytest.skip(
            f"Parsed Mobilise-D test set not found at {TVS_TEST_DIR}. "
            "Build it with data_parsing/MOBILISE_D_parsing.py."
        )

    def load(name):
        with open(TVS_TEST_DIR / name, "rb") as f:
            return pickle.load(f)

    acc = np.asarray(load("acc.p"))
    if acc.shape[1] != 3:
        acc = np.transpose(acc, (0, 2, 1))

    labels = {
        name: np.asarray(load(f"{name}.p"), dtype=float)
        for name in ("gait_speed", "cadence", "gait_length", "regularity")
    }
    return acc, labels, np.asarray(load("subjects.p"))


@pytest.fixture(scope="session")
def rush_cfg():
    """conf/config_rush.yaml, composed through Hydra exactly as the pipeline does."""
    from hydra import compose, initialize

    with initialize(config_path="../conf", version_base="1.1"):
        return compose(config_name="config_rush")
