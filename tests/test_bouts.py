"""Bout merging and filtering.

RUSH/rush_pipeline.py::merge_gait_bouts turns second-level walking predictions into
bouts: gaps shorter than ``merge_interval`` are bridged, then bouts shorter than
``min_bout_duration`` are dropped.

It has one real defect -- it indexes ``bout_starts[-1]`` unconditionally, so a subject
with no detected walking raises IndexError. In the pipeline that exception is swallowed by
a broad ``except`` and the subject silently vanishes from the output CSV.

The remaining tests here are regression guards for behaviour that is already correct,
including the merging of chains of three or more nearby bouts. (The replacement
implementation in the extraction pipeline carries a docstring claiming the for-loop
version mis-handles such chains. It does not: the two implementations agree on all 196605
exhaustive input/parameter combinations over 16-sample inputs, and on 3000 random larger
ones. The claim is not reproducible and no fix is needed for it.)

Predictions are at 1 Hz and ``sec_per_sample=1``, matching the pipeline, so all
thresholds below are in seconds.
"""

import numpy as np
import pytest

from rush_pipeline import merge_gait_bouts

SEC_PER_SAMPLE = 1
MIN_BOUT = 10
MERGE_GAP = 3


def merge(pred):
    return merge_gait_bouts(np.asarray(pred, dtype=int), SEC_PER_SAMPLE, MIN_BOUT, MERGE_GAP)


def spans(pred):
    """[(start, end)] of the 1-runs in a binary array, end exclusive."""
    d = np.diff(np.concatenate([[0], np.asarray(pred, dtype=int), [0]]))
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


@pytest.mark.xfail(
    strict=True,
    reason="Known bug: merge_gait_bouts indexes bout_starts[-1] on an empty array. "
           "Fixed in Phase 1.4a; remove this marker then.",
)
def test_no_walking_detected_returns_all_zeros():
    """A subject who never walks is a legitimate result, not an error.

    rush_pipeline.py calls this unconditionally after gait detection, and its broad
    except turns the IndexError into a silently dropped subject.
    """
    assert merge(np.zeros(600, dtype=int)).sum() == 0


def test_single_long_bout_is_kept():
    pred = np.zeros(100, dtype=int)
    pred[20:50] = 1                      # 30 s, comfortably over the minimum
    assert spans(merge(pred)) == [(20, 50)]


def test_bout_shorter_than_minimum_is_dropped():
    pred = np.zeros(100, dtype=int)
    pred[20:25] = 1                      # 5 s < MIN_BOUT
    assert merge(pred).sum() == 0


def test_bout_exactly_at_the_minimum_is_kept():
    pred = np.zeros(100, dtype=int)
    pred[20:20 + MIN_BOUT] = 1
    assert spans(merge(pred)) == [(20, 20 + MIN_BOUT)]


def test_two_bouts_within_the_gap_are_merged():
    pred = np.zeros(100, dtype=int)
    pred[10:16] = 1                      # 6 s
    pred[18:24] = 1                      # 6 s, 2 s gap -> merged span is 14 s
    assert spans(merge(pred)) == [(10, 24)]


def test_two_bouts_beyond_the_gap_stay_separate():
    pred = np.zeros(100, dtype=int)
    pred[10:25] = 1                      # 15 s
    pred[45:60] = 1                      # 15 s, 20 s gap
    assert spans(merge(pred)) == [(10, 25), (45, 60)]


def test_chain_of_three_nearby_bouts_merges_into_one():
    """Regression guard: each bout is under the minimum, the merged chain is over it."""
    pred = np.zeros(100, dtype=int)
    pred[0:5] = 1
    pred[7:12] = 1                       # 2 s gap
    pred[14:19] = 1                      # 2 s gap
    assert spans(merge(pred)) == [(0, 19)]


def test_merged_chain_still_dropped_when_total_is_too_short():
    pred = np.zeros(100, dtype=int)
    pred[0:3] = 1
    pred[5:8] = 1                        # merged span is 8 s < MIN_BOUT
    assert merge(pred).sum() == 0


def test_bout_running_to_the_end_of_the_recording():
    pred = np.zeros(60, dtype=int)
    pred[40:] = 1                        # 20 s, ends flush with the array
    assert spans(merge(pred)) == [(40, 60)]


def test_bout_starting_at_sample_zero():
    pred = np.zeros(60, dtype=int)
    pred[:20] = 1
    assert spans(merge(pred)) == [(0, 20)]


def test_all_walking():
    assert merge(np.ones(600, dtype=int)).sum() == 600
