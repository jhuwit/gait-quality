"""The two remaining Tier-1 crash paths in RUSH/rush_pipeline.py.

Both live inside process_and_analyze_subject, a ~200-line function whose broad
``except Exception`` (rush_pipeline.py:747) turns any failure into one log line and a
subject silently missing from the output CSV. Neither is reachable by a unit test today
without a real recording on disk, so what is pinned here is the arithmetic itself, copied
from the lines cited. When Phase 1 extracts these into gait_quality/, the tests move onto
the real functions and the xfail markers come off.

Marked ``strict=True``: once fixed, the unexpected pass fails the suite, which is the
signal to update these tests rather than leave them lying.
"""

import numpy as np
import pytest

from rush_pipeline import NUM_BATCHES, WINDOW_SEC


def windows_in(minutes, step_sec=1, window_sec=WINDOW_SEC):
    """Number of sliding windows a recording of `minutes` yields (1 window/second)."""
    return int(minutes * 60 - window_sec) // step_sec + 1


@pytest.mark.xfail(
    strict=True,
    reason="Known bug: rush_pipeline.py:826 computes batch_size = n_windows // 500, "
           "which is 0 for recordings under ~8.5 min, and range(0, n, 0) raises "
           "ValueError. Fixed in Phase 1.5 by taking batch size from config.",
)
@pytest.mark.parametrize("minutes", [1, 5, 8])
def test_short_recording_batch_size_is_usable(minutes):
    """Any recording long enough to window at all must be batchable."""
    n_windows = windows_in(minutes)
    assert n_windows > 0, "precondition: the recording yields windows"

    batch_size = n_windows // NUM_BATCHES          # rush_pipeline.py:826
    assert batch_size > 0, (
        f"{minutes} min -> {n_windows} windows -> batch_size {batch_size}; "
        f"range(0, n, 0) raises ValueError and the subject is dropped."
    )


def test_long_recording_batch_size_is_fine():
    """Guard the guard: the bug is specific to short recordings."""
    assert windows_in(60) // NUM_BATCHES > 0


@pytest.mark.xfail(
    strict=True,
    reason="Known bug: rush_pipeline.py:690 computes days_array = np.repeat(arange("
           "num_days), len(flat) // num_days), which raises ZeroDivisionError when the "
           "recording is under 24 h. Fixed in Phase 3.1 via start_sample // samples_per_day.",
)
@pytest.mark.parametrize("hours", [5, 12, 23])
def test_sub_day_recording_day_assignment(hours):
    """A recording shorter than a day still has bouts, all belonging to day 0."""
    target_fs = 30
    n_samples = int(hours * 3600 * target_fs)
    num_days = n_samples // (24 * 3600 * target_fs)     # 0 for anything under a day

    days_array = np.repeat(np.arange(num_days), n_samples // num_days)  # :690
    assert len(days_array) == n_samples


def test_day_assignment_covers_every_sample():
    """The same line truncates: days_array can be shorter than the signal.

    len == num_days * (n // num_days), so when n is not divisible by num_days the tail
    samples have no entry and a bout starting there raises IndexError.
    """
    target_fs = 30
    n_samples = 30 * 3600 * 60 + 7                      # 2.5 days plus a remainder
    num_days = n_samples // (24 * 3600 * target_fs)
    days_array = np.repeat(np.arange(num_days), n_samples // num_days)

    last_sample = n_samples - 1
    assert last_sample >= len(days_array), (
        "Expected the documented truncation. If this now covers every sample the line "
        "has been fixed -- update or remove this test."
    )
