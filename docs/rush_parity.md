# RUSH pipeline parity: `pipelines/rush.py` vs the old pipeline

What changes when RUSH moves from `RUSH/rush_pipeline.py` to `pipelines/rush.py`, measured
rather than argued.

**Status: preliminary.** Three subjects, not the twenty the plan called for. See
[Limitations](#limitations) before relying on this.

---

## Headline: the Otsu cap does not change RUSH results

The static pre-filter cap added in Phase 1b is the change with the largest potential blast
radius, so it was measured first, per subject, by running detection twice over the same
preprocessed signal — once with the cap and once without (the old behaviour).

| Subject | Days | Otsu ÷ ceiling | Windows below Otsu | Capped == uncapped |
|---|---|---|---|---|
| `00130005_05` | 3.0 | 2.1× | 82.0% | **yes, exactly** |
| `05389430_09` | 3.0 | 5.4× | 77.7% | **yes, exactly** |
| `68674694_04` | 3.0 | 6.4× | 79.6% | **yes, exactly** |

Walking time, bout count, and the median of speed, cadence, stride length and regularity
are **identical** with and without the cap on all three subjects.

### This corrects an earlier overstatement

On first running a real recording the log reported that without the cap the filter "would
discard 439,468 of 777,591 windows that are moving", and that was described as though 56%
of gait windows were being lost. That was wrong.

Those are windows the filter *skips before inference*, not gait windows lost. On a real
free-living recording the Otsu threshold sits above the absolute static ceiling but still
**below the variance of any window the classifier would call gait**, so skipping them
changes nothing. The windows between the ceiling and the Otsu threshold are low-movement
windows that would have been classified non-gait anyway.

The cap matters only when a recording has **no stationary mode at all**, which is when
Otsu is forced to split the active distribution itself. The 27-minute continuous-walking
fixture is exactly that case, and there the cap recovers 779 of 1619 windows. Free-living
RUSH recordings are not that case.

So the cap is a **safety net for short and highly active recordings, and a no-op for
typical RUSH data**. It is worth keeping on both counts, but it does not invalidate any
existing RUSH output.

---

## Differences against the production outputs

Compared with the existing production bout tables in
`D:/RUSH/rush_pipeline/outputs/axivity/bouts`:

| Subject | Walking (new) | Walking (prod) | Bouts (new) | Bouts (prod) |
|---|---|---|---|---|
| `00130005_05` | 0.5 min | 0.7 min | 2 | 2 |
| `05389430_09` | 68.3 min | 72.9 min | 170 | 182 |
| `68674694_04` | 77.1 min | 75.9 min | 235 | 222 |

Differences are within roughly ±15% and go in **both directions**, which rules out a
simple scale error but does not identify a cause.

**These differences cannot be attributed to any single change from this data.** Several
things differ at once between the two pipelines:

- non-wear thresholds and the `max_gap_minutes` imputation policy, which change how much
  signal survives preprocessing and therefore which bouts exist at all
- cadence `max_mu`: the production config on `D:` still carries 160, where the released
  checkpoint was trained with 150
- the wear-time validation now running before imputation rather than after

Isolating them means holding all but one fixed, which the current run does not do. Until
that is done, the right reading is "the two pipelines broadly agree on these three
subjects", not "change X caused difference Y".

---

## Limitations

Stated plainly, because a parity table that overstates its coverage is worse than none.

1. **Three subjects, not twenty.** Each takes roughly 15 minutes of wall clock — read,
   preprocess, then two full detection and quality passes over three days at 50 Hz. A
   twenty-subject run is several hours and has not been done.
2. **The specific hard cases in the plan were not covered.** The plan asked for a subject
   with no detected walking, one under 8.5 minutes, and one that currently fails — the
   three Tier-1 crash paths. None of the three sampled subjects is any of those. Those
   paths are covered by unit tests (`tests/test_known_crash_paths.py`,
   `tests/test_detection.py`) but not yet against real RUSH recordings.
3. **All three are Axivity `.cwa.gz`, three days, calibration OK.** No GENEActiv, no
   `.mat`, no calibration failure, no long recording.
4. **The production comparison is confounded**, as above.
5. **The signal-processing features are not ported**, so entropy, PSD shape and arm swing
   have no counterpart to compare. They remain in `D:/RUSH/rush_pipeline/extraction`.

## Reproducing

The comparison script is not committed — it hardcodes `D:` paths and subject
identifiers. To redo it, for each subject: read, preprocess once, then call
`gait_quality.detection.find_bouts` twice with `static_variance_ceiling` set to
`detection.STATIC_VARIANCE_CEILING` and to `float("inf")`, and compare the resulting
window tables.

## What this does not cover

Retiring `RUSH/rush_pipeline.py` needs more than this: the twenty-subject run including
the three crash-path cases, and one full production run through the new path. Until then
the old pipeline stays in the repository, carrying a deprecation warning.
