# ElderNet inference tutorial: from gait detection to gait quality

This folder is a guided walkthrough of the **inference** half of ElderNet — how a raw
wrist accelerometer recording becomes per-bout gait speed, cadence, stride length and
stride regularity.

It is aimed at someone who wants to run the released models on **their own IMU data**
and needs to know exactly what the checkpoints expect.

> ### To *run* the models, use the pipeline; read this to *understand* them
>
> ```bash
> python -m pipelines.general --input my_wrist.cwa
> python -m pipelines.general --input my_wrist.npy --fs 100
> python -m pipelines.general --input recordings/ --outdir results/
> ```
>
> `pipelines/general.py` is the supported entry point. It reads Axivity `.cwa`,
> ActiGraph `.gt3x`, GENEActiv `.bin`, MATLAB `.mat`, `.npy` and `.csv` (each also
> `.gz`), applies the full preprocessing chain — gravity calibration, non-wear
> detection, imputation, wear-time validation — and writes `windows.csv`, `bouts.csv`
> and `summary.csv`. Reading the three device binaries needs a **Java runtime on PATH**,
> which actipy uses to decode them.
>
> This tutorial is the annotated version of the same chain, kept because the commentary
> is the point: it explains what each checkpoint expects and where the silent failures
> are. The code below is deliberately simplified and does **not** include the
> preprocessing the pipeline does.

---

## Quick start

```bash
# 0. Environment (once)
conda env create -f environment.yml && conda activate ElderNet
#    or: pip install -r requirements.txt

# 1. Check the whole pipeline runs, with no data at all (synthetic signal)
python tutorials/eldernet_inference_tutorial.py --demo

# 2. Run it on your own recording: an (N, 3) array in units of g, any sampling rate
python tutorials/eldernet_inference_tutorial.py \
    --input my_wrist_acc.npy --fs 100 --start-time "2026-01-01 08:00:00"

# 3. For a real multi-day recording, add gravity calibration + non-wear detection
python tutorials/eldernet_inference_tutorial.py \
    --input my_wrist_acc.npy --fs 100 --use-actipy
```

Outputs land in `tutorials/output/`:

| File | One row per | Contents |
|---|---|---|
| `windows.csv` | 10-second walking window | timestamp, bout id, all four metrics |
| `bouts.csv` | walking bout | start, duration, median of each metric |
| `summary.txt` | recording | walking time, bout count, median / p10 / p90 per metric |

> **The `--demo` signal is synthetic.** It exists so you can verify the plumbing and
> your environment before you have data. The numbers it produces are meaningless — do
> not read anything into them.

---

## The pipeline at a glance

```
raw IMU (N x 3, any Hz)
    │  1. load — units of g, tri-axial, wrist
    ▼
calibrate + resample to 30 Hz                       actipy (optional but recommended)
    │  2. preprocess
    ▼
sliding windows: 10 s long, 9 s overlap             (M, 300, 3) → model sees (B, 3, 300)
    │  3. window
    ▼
┌───────────────────────────────┐
│  gait detection (2-class)     │   ElderNet + Classifier head
└───────────────────────────────┘
    │  4-5. window labels → centre-second vote → merge gaps <3 s → drop bouts <10 s
    ▼
walking bouts  ──► re-window inside each bout
    │
    ▼
┌───────────────────────────────┐
│  gait speed    (0–2 m/s)      │
│  cadence       (0–150 spm)    │   4 independent ElderNet regressors,
│  stride length (0–2 m)        │   one checkpoint each
│  regularity    (0–1)          │
└───────────────────────────────┘
    │  6-7. per-window → per-bout median → recording summary
    ▼
windows.csv / bouts.csv / summary.txt
```

---

## Step by step

Each step below maps to a function in `eldernet_inference_tutorial.py` and to its
counterpart in the production pipeline.

### 1. Input contract

`load_acceleration()` — the models were trained on **tri-axial wrist acceleration in
units of _g_** (1 g ≈ 9.81 m/s²). Two things matter more than anything else in this
document:

- **Units.** If your IMU reports m/s², divide by 9.81. A gravity-calibrated signal at
  rest has magnitude ≈ 1.0. This is the single most common way to get plausible-looking
  but wrong predictions.
- **No normalisation.** Fine-tuning and inference feed the calibrated signal to the
  network as-is. Per-window standardisation exists in this repo
  (`dataset/dataloader.py:44`) but is applied **only** in the self-supervised
  pre-training dataset (`SSL_dataset`, `dataset/dataloader.py:204`). Do not standardise
  your windows at inference.

Axis order is not critical: training used axis-switching and rotation augmentation
(`conf/augmentation/all.yaml`), so the models have some invariance to how the device
was oriented on the wrist. Sensor **placement** is a different matter — see
[Assumptions](#assumptions-and-gotchas).

### 2. Preprocessing

`preprocess()` — resamples to **30 Hz**, which is fixed by the architecture, and
optionally runs [actipy](https://github.com/OxWearables/actipy) for gravity calibration
and non-wear detection (`--use-actipy`), exactly as `rush_pipeline.py:535` does.

For real multi-day recordings the production pipeline does more, and you probably want
it too:

| Production step | Where | Why |
|---|---|---|
| Gravity calibration | actipy | Removes per-device offset/scale drift |
| Non-wear detection | actipy | Non-wear is not walking, but it is not rest either -- counted as either, it biases daily walking time and activity totals. You cannot tell "did not walk" from "was not wearing it" |
| Non-wear imputation | `rush_pipeline.py:83` (`imputeMissing`) | Fills gaps with same-time-of-day values so daily totals are not biased |
| Drop first/last day | `rush_pipeline.py:146` | Partial days distort per-day summaries |

The tutorial drops non-wear samples instead of imputing, which is fine for a short clip
and wrong for a week-long recording: after dropping, the array is contiguous again, so a
single window can splice together signal from both sides of a removed gap. Use
`imputeMissing` (or split the recording at each gap) for anything longer than a session.

### 3. Windowing

`make_windows()` — 10-second windows (300 samples at 30 Hz) with 9 seconds of overlap,
so the stride is 1 second and you get **one prediction per second**.

The window array is `(M, 300, 3)`; the network wants channels-first `(B, 3, 300)`.
`process_batch()` (`rush_pipeline.py:257`) transposes automatically when
`shape[1] != 3`, which is why you will see both layouts in the codebase.

### 4. Loading the models

`build_model()` — every model is the same backbone with a different head:

```
Input (3 x 300)
  → ResNet-18 1D feature extractor        (SSL pre-trained on UK Biobank)   models.py:253
  → LinearLayers, 3 FC layers → 128-d     (the "ElderNet" part)             models.py:130
  → head:  Classifier (2 logits)  |  Regressor (max_mu · sigmoid)           models.py:63 / :73
```

`setup_model()` (`utils.py:945`) builds this, and `load_weights()` (`utils.py:1000`)
loads the checkpoint. The settings below mirror `conf/config_rush.yaml`, and each one
must match the checkpoint:

| Model | `feature_vector_size` | `num_layers_regressor` | `batch_norm` | `max_mu` | Output |
|---|---|---|---|---|---|
| `gait_detection` | 128 | – (classifier, 2 outputs) | – | – | gait / not gait |
| `gait_speed` | 128 | 0 | False | **2.0** | m/s |
| `cadence` | 128 | 1 | True | **150** | steps/min |
| `gait_length` | 128 | 1 | True | **2.0** | m |
| `regularity` | 128 | 1 | False | **1.0** | 0–1, unitless |

**`max_mu` is not cosmetic.** The regression head ends in `max_mu * sigmoid(x)`
(`models.py:113`), so `max_mu` is a hard multiplier on every prediction. Using 160 for
cadence instead of 150 rescales every value by +6.7% and inflates test MAE from 2.86 to
7.08 steps/min. (The table at the top of the main `README.md` still says "0–160
steps/min" — that is stale; `conf/models_config.txt` and `conf/config_rush.yaml` are
correct at 150.)

**Silent-failure guard.** `load_weights()` keeps only checkpoint keys that match the
model it was given and leaves everything else at its random initialisation, printing
just a count. If your architecture settings are wrong, you get *predictions*, not an
error. The tutorial therefore checks explicitly that every model parameter is present
in the checkpoint and raises if not — worth keeping if you adapt this code:

```python
checkpoint_keys = set(torch.load(weights_path, map_location="cpu").keys())
missing = [k for k in model.state_dict() if k not in checkpoint_keys]
if missing:
    raise RuntimeError(...)
```

For the released checkpoints, expect 139–146 tensors loaded per model. (Keys prefixed
with `regressor.var.` are in the files but unused: they belong to an uncertainty head
that is disabled, and `load_weights` filters them out.)

### 5. Gait detection → walking bouts

`detect_walking_bouts()` — three sub-steps, and the last two matter as much as the
classifier itself:

1. **Window classification.** Two logits per window → `argmax` → gait / not gait.
2. **Centre-second voting** (`calc_second_prediction`, `rush_pipeline.py:271`). Windows
   overlap by 9 s, so each window's label is assigned to its *centre* second rather than
   its whole span. Without this, every bout would be smeared 10 s wide.
3. **Bout construction** (`merge_gait_bouts`, `rush_pipeline.py:315`). Gaps shorter than
   3 s are merged, then bouts shorter than 10 s are dropped. The result is expanded back
   to 30 Hz and labelled with bout ids (`detect_bouts`, `rush_pipeline.py:366`).

Both thresholds are analysis choices, not model properties. A 10-second minimum bout
suits daily-living analysis of older adults; if you are studying short in-lab walks,
lower it.

> Note: `merge_gait_bouts` indexes `bout_starts[-1]` and raises `IndexError` if *no*
> walking was detected. The tutorial guards against this before calling it.

### 6. Gait quality estimation

`estimate_quality()` — the four regressors run **only on windows inside a detected
bout**, re-windowed within bout boundaries so no window straddles a bout edge. Running
them on non-walking data produces confident, meaningless numbers.

Two extras are computed for cross-checking:

- **`regularity_signal_processing`** — the classical autocorrelation estimate
  (`regularity.py`, `calc_regularity`). ElderNet's regularity model was trained against
  the *lower-back* version of this measure, so the two are related but not
  interchangeable at the wrist. Comparing them is a useful sanity check, not a ground truth.
- **`stride_length_indirect_m`** — stride length re-derived from the other two heads,
  `120 × speed / cadence`. It uses three independently trained models, so agreement
  between the direct and indirect estimates is evidence the whole chain is behaving.

### 7. Aggregation

`build_tables()` — per-second window predictions are noisy; the unit of analysis is the
**bout median**, then the recording-level median and 10th/90th percentiles across
windows. `rush_pipeline.py:379` (`calculate_statistics`) additionally produces per-day
walking time, step counts, and higher moments (kurtosis, skewness) for week-long
recordings.

---

## Assumptions and gotchas

Read this section before running the models on data from a different study.

| Assumption | Why it matters |
|---|---|
| **Units of _g_**, gravity-calibrated | Wrong units → plausible but wrong predictions, no error raised |
| **No per-window standardisation** at inference | Standardisation is pre-training only; applying it here silently degrades output |
| **Wrist-worn** | The paper's models are wrist models. Waist/ankle/lower-back data is out of distribution — the numbers you get back will look reasonable and will not be trustworthy |
| **30 Hz, 10-second windows** | Fixed by the architecture. Resample; do not change the window length without retraining |
| **`max_mu` matches the checkpoint** | Hard multiplier on the output (see step 4) |
| **Older adults** | Both the fine-tuning cohort (Mobilise-D TVS) and the target population (RUSH MAP) are older adults, including impaired gait. Expect a shift on young healthy cohorts |
| **Gait detection precedes everything** | Quality metrics are only meaningful on detected walking |

Two repository-level things to know:

- **Step counting is available in `RUSH/rush_pipeline.py`, not here.**
  `weights/step_count_weights.pt` is in the repository (`conf/config_rush.yaml`,
  `step_count` block: `feature_vector_size` 128, `num_layers_regressor` 1,
  `batch_norm` True, `max_mu` **25**). Note that `max_mu` is steps *per 10-second
  window*, not per minute — multiply by 6 to compare against cadence. This tutorial
  keeps to the four quality metrics; run the production pipeline if you need step
  counts.
- **`name_start_idx`** appears in the configs but is not passed by `rush_pipeline.py` or
  `inference.py`, so it defaults to 0. That is correct for the released checkpoints —
  their keys have no prefix to strip — so the config values of `1` are vestigial.

---

## Adapting this to your own IMU data

| Your setup | What to do |
|---|---|
| Wrist, any sampling rate ≥ 30 Hz, units of g | Run as-is. Resampling is handled for you |
| Units of m/s² | Divide by 9.81 before loading |
| Different device / calibration | Use `--use-actipy` so gravity calibration is applied consistently |
| Different sensor placement | Do **not** trust the outputs without validating against a reference. Placement change is the largest distribution shift here |
| Different population (e.g. young, or a different disease group) | Validate on a labelled subset first; expect a systematic bias you may need to correct |
| You have reference gait labels | Go to [validation](#validating-on-your-data), then consider fine-tuning |

If validation shows a shift, the escalation ladder is:

1. **Recalibrate the output** — fit a simple linear correction on a labelled subset.
   Cheapest, and often enough for a systematic offset.
2. **Fine-tune the head only** — freeze the feature extractor, retrain the FC layers and
   regressor. See `final_training.py`.
3. **Fine-tune end to end** — needs the most labelled data and risks losing the benefit
   of the SSL pre-training. The full training path is
   `hyperparameter_tuning.py` → `final_training.py` → `inference.py`, documented in the
   main `README.md`.

### Validating on your data

If you have windowed data with reference labels, `inference.py` reports MAE, RMSE, MAPE,
R² and ICC, and saves a correlation plot:

```bash
python inference.py \
    model.weights_path=weights/gait_speed_weights.pt \
    data.data_root=/path/to/your/Test \
    data.max_mu=2 data.labels=gait_speed.p
```

It expects `acc.p` (N, 3, 300), `subjects.p` and a label pickle in `data.data_root` —
the format `data_parsing/MOBILISE_D_parsing.py` produces. **Remember to set
`data.max_mu` to match the checkpoint** (2 for speed and stride length, 150 for cadence,
1 for regularity); it is a separate config key from the model weights and is not
validated against them.

---

## Map to the pipelines

`pipelines/general.py` is built on the `gait_quality` core, which is where each of these
steps now lives:

| Tutorial | `gait_quality` core |
|---|---|
| `load_acceleration()` | `gait_quality.io.read_recording()` — every format, one contract |
| `preprocess()` | `gait_quality.preprocessing.preprocess()` — plus calibration checks, wear time, imputation |
| `make_windows()` / `detect_walking_bouts()` | `gait_quality.detection.find_bouts()` |
| `estimate_quality()` | `gait_quality.quality.estimate_quality()` |
| `build_tables()` | `gait_quality.quality.summarise_bouts()` / `summarise_recording()` |

The older `RUSH/rush_pipeline.py` is still present and still runs, but it is wired to the
RUSH MAP file layout and is being retired in favour of `pipelines/rush.py`:

| Tutorial | `RUSH/rush_pipeline.py` |
|---|---|
| `load_acceleration()` | `load_mat_file()` + device-specific parsing, `:501` |
| `preprocess()` | `actipy_process` + `imputeMissing` + `drop_first_last_days`, `:535` |
| `make_windows()` | inline list comprehension, `:574` |
| `build_model()` / `load_models()` | six `setup_model()` calls in `main()`, `:789` |
| `detect_walking_bouts()` | `:591`–`:600` |
| `estimate_quality()` | `:662`–`:681` (plus step counting) |
| `build_tables()` | `calculate_statistics()`, `:379` |

The production pipeline additionally handles Axivity/GENEActiv `.mat` readers, ENMO and
TDPA physical-activity measures, per-day step counts, and batching across many subjects.
Once this tutorial runs on your data, moving to `rush_pipeline.py` is mostly a matter of
writing the reader for your file format.

---

## Reference

Brand YE, Buchman AS, Kluge F, et al. *Continuous Assessment of Daily-Living Gait Using
Self-Supervised Learning of Wrist-Worn Accelerometer Data.* npj Digital Medicine, 2026.
[doi:10.1038/s41746-026-02528-2](https://www.nature.com/articles/s41746-026-02528-2)
