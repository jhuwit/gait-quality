# ElderNet: Gait Quality Estimation for Older Adults

![Pipeline Overview](imgs/pipeline.png)

## Overview

This repository implements **ElderNet**, a deep learning model for estimating gait quality metrics from wrist-worn accelerometer data, optimized for older adults including those with impaired gait. The model uses self-supervised learning (SSL) pre-trained on UK Biobank data and is fine-tuned to predict four continuous gait metrics:

| Metric | Range | Description |
|--------|-------|-------------|
| **Gait Speed** | 0-2 m/s | Walking velocity |
| **Stride Length** | 0-2 m | Distance per stride |
| **Cadence** | 0-150 steps/min | Stepping rate |
| **Stride Regularity** | 0-1 | Gait consistency measure |
| **Step Count** | 0-25 steps / 10 s | Steps per window (x6 for steps/min) |

**Paper**: ["Continuous Assessment of Daily-Living Gait Using Self-Supervised Learning of Wrist-Worn Accelerometer Data"](https://www.nature.com/articles/s41746-026-02528-2)

### What these models assume

Worth reading before pointing them at your data. None of these produce an error when
violated -- they produce plausible numbers that are wrong.

| Assumption | Why it matters |
|---|---|
| **Wrist-worn** | These are wrist models. Waist, ankle and lower-back data are out of distribution; the outputs will look reasonable and will not be trustworthy |
| **Units of _g_, gravity-calibrated** | At rest the *vector magnitude* is ~1.0 (individual axes depend on orientation and may sit near 0 or -1). If your device reports m/s^2, divide by 9.81 |
| **Older adults, including impaired gait** | Fine-tuned on Mobilise-D TVS and targeted at RUSH MAP. Expect a systematic shift on young healthy cohorts |
| **30 Hz, 10-second windows** | Fixed by the architecture. Resampling is handled for you; changing the window length needs retraining |
| **Gait detection precedes everything** | Quality metrics are only meaningful on detected walking |

If you have reference labels, validate on a labelled subset first. The escalation ladder
when validation shows a shift is: recalibrate the output with a linear correction, then
fine-tune the head only, then fine-tune end to end.

---

## Quick start

```bash
pip install -r requirements.txt && pip install -e . --no-deps

# Any supported device, any sampling rate
python -m pipelines.general --input my_wrist.cwa
python -m pipelines.general --input my_wrist.npy --fs 100
python -m pipelines.general --input recordings/ --outdir results/
```

Outputs `windows.csv` (one row per 10-second walking window), `bouts.csv` (one row per
walking bout) and `summary.csv` (one row per recording).

**[`tutorials/`](tutorials/README.md) explains what the checkpoints expect** and where the
silent failure modes are -- read it before trusting output from a new data source.

### Check your installation reproduces our numbers

[`examples/`](examples/README.md) holds a 13-minute wrist recording and the outputs it
produced here, so you can confirm your environment before pointing the pipeline at your
own data:

```bash
python -m pipelines.general --input examples/toy_wrist.csv.gz --fs 100 \
       --device cpu --outdir /tmp/toy      # -> 6 bouts, 7.8 min walking

pytest tests/test_example_reproduction.py -q   # diffs all three outputs, ~15 s
```

The recording is an excerpt of the Mobilise-D TVS dataset, redistributed under its CC BY
4.0 licence; `examples/README.md` has the attribution, the reference environment, and what
the comparison does and does not assert.

### Supported input formats

| Format | Device | Notes |
|---|---|---|
| `.cwa`, `.cwa.gz` | Axivity AX3/AX6 | via actipy; **needs a Java runtime on PATH** |
| `.gt3x`, `.gt3x.gz` | ActiGraph | via actipy; **needs a Java runtime on PATH** |
| `.bin`, `.bin.gz` | GENEActiv | via actipy; **needs a Java runtime on PATH** |
| `.mat` | RUSH MATLAB exports | Layout detected from file contents, not the filename |
| `.npy` | Any, as an `(N, 3)` array | Pass `--fs` |
| `.csv`, `.csv.gz` | Any, with `x,y,z` columns | Pass `--fs`, or include a `time` / `timestamp` / `datetime` column that pandas can parse, in which case the rate is inferred from it |

The three device binaries are decoded by [actipy](https://github.com/OxWearables/actipy),
which shells out to a Java parser -- so a JRE must be on PATH for those, and only those.
The sampling rate is read from the file rather than assumed.

Adding another device means writing one reader that returns a `Recording`; nothing
downstream changes. See `gait_quality/io/readers.py`.

---

## Architecture

### Model Overview

ElderNet extends a ResNet-18 backbone with additional fully connected layers tailored for older adult gait analysis:

```
Input (3 x 300)                    # 10 sec @ 30 Hz, tri-axial accelerometer
    │
    ▼
┌─────────────────────────────┐
│  ResNet-18 Feature Extractor │   # Pre-trained on UK Biobank (SSL)
│  (1D Convolutional)          │   # Output: 1024-dim feature vector
└─────────────────────────────┘
    │
    ▼
┌─────────────────────────────┐
│  LinearLayers (3 FC layers)  │   # 1024 → 512 → 256 → 128
│  + Optional ReLU             │   # Adapted for older adults
└─────────────────────────────┘
    │
    ▼
┌─────────────────────────────┐
│  Task-Specific Head          │
│  - Regressor (continuous)    │   # Sigmoid activation scaled by max_mu
│  - Classifier (binary)       │   # For gait detection
└─────────────────────────────┘
    │
    ▼
Output: Gait Metric Prediction
```

### Key Components

| Component | Location | Description |
|-----------|----------|-------------|
| `Resnet` | `models.py:253` | 1D ResNet-18 backbone for accelerometer data |
| `ElderNet` | `models.py:608` | Wrapper adding FC layers to ResNet |
| `LinearLayers` | `models.py:130` | Three FC layers (1024→512→256→128) |
| `Regressor` | `models.py:73` | Regression head with sigmoid output scaled to metric range |
| `Classifier` | `models.py:63` | Binary classification head for gait detection |

### Pre-trained Weights

| File | Description |
|------|-------------|
| `weights/ssl_ukb_weights.mdl` | SSL pre-trained ResNet on UK Biobank |
| `weights/ssl_eldernet_weights.mdl` | SSL pre-trained ElderNet |
| `weights/gait_speed_weights.pt` | Fine-tuned gait speed model |
| `weights/gait_length_weights.pt` | Fine-tuned stride length model |
| `weights/cadence_weights.pt` | Fine-tuned cadence model |
| `weights/regularity_weights.pt` | Fine-tuned stride regularity model |
| `weights/step_count_weights.pt` | Fine-tuned step count model (`max_mu` 25, steps per 10 s) |
| `weights/gait_detection_weights.pt` | Fine-tuned gait/non-gait classifier |

> **`max_mu` is not cosmetic.** Every regression head ends in `max_mu * sigmoid(x)`, so it
> is a hard multiplier on every prediction, and it lives in config rather than in the
> checkpoint. Two wrong values have shipped historically (cadence 160 instead of 150, step
> count 30 instead of 25); each inflated every prediction while leaving correlation
> untouched, which is why only absolute error catches it.
> `tests/test_metric_accuracy.py` now guards this.

---

## Installation

### Requirements

- Python 3.10
- CUDA 11.7 (optional, for GPU acceleration)

### Option 1: pip

```bash
git clone https://github.com/<username>/gait-quality.git
cd gait-quality
pip install -r requirements.txt
pip install -e . --no-deps        # makes gait_quality/ and pipelines/ importable
```

`--no-deps` is deliberate: the pinned scientific stack is installed by the line above, and
letting pip re-resolve torch inside a working CUDA environment is an easy way to break it.

Verify the install:

```bash
pytest tests -q
```

A fresh clone runs ~170 tests with no data at all; the rest need the parsed Mobilise-D
dataset and skip without it.

> **Reading Axivity `.cwa`, ActiGraph `.gt3x` or GENEActiv `.bin` also needs a Java
> runtime on PATH.** actipy decodes those three formats by shelling out to a Java parser.
> Nothing else in the pipeline uses Java, so `.mat`, `.npy` and `.csv` work without it.
> `java -version` should print something.

### Option 2: conda

```bash
git clone https://github.com/<username>/gait-quality.git
cd gait-quality
conda env create -f environment.yml
conda activate ElderNet
```

---

## Data Acquisition and Preparation

### Step 1: Download Mobilise-D Dataset

> **Use TVS v1.0.2 or newer.** Earlier releases do not contain enough wrist data to run this pipeline.
> See [Dataset version notes](#dataset-version-notes) below before you start.

1. Download the **Mobilise-D Technical Validation Study (TVS) dataset, v1.0.2** from
   [Zenodo record 15861907](https://zenodo.org/records/15861907) — the six cohort ZIPs
   (`CHF.zip`, `COPD.zip`, `HA.zip`, `MS.zip`, `PD.zip`, `PFF.zip`, ~58 GB total)
2. Extract all cohort folders to a local directory

**Expected directory structure:**
```
<DATA_ROOT>/
├── CHF/
│   ├── 5001/                   # anonymized participant ID
│   │   └── Free-living/
│   │       └── data.mat
│   ├── 5002/
│   └── ...
├── COPD/
├── HA/
├── MS/
├── PD/
└── PFF/
```

### Step 2: Verify Participant Data

**No participant list is needed.** In TVS v1.0.2 the INDIP wrist unit is present for every participant
except `CHF5084`, `CHF5086` and `CHF5089`. The parsing script iterates over all participants it finds and
prints a `[SKIP]` line for any subject without a wrist or lower-back INDIP unit, so you can point it at the
whole dataset directly.

> **Participant IDs**: earlier versions of this README listed the participant IDs used in the paper. Those
> were the internal Mobilise-D IDs from the pre-release data. Zenodo IDs are *double pseudonymized* and do
> **not** correspond to them; the ID mapping was destroyed during anonymization and is not recoverable, so
> those numbers cannot be resolved against the public release. They have been removed to avoid confusion.
> The participants themselves are the same people — only the labels differ.

> **Note**: `participant_information.xlsx` (demographics) and the dataset `README.md` are attached to the
> [v1.0.1 record (13987963)](https://zenodo.org/records/13987963), not to v1.0.2. Download them from there
> if you need them; use the **v1.0.2** cohort ZIPs for the actual data.

<a id="dataset-version-notes"></a>
### Dataset version notes (v1.0.0 → v1.0.2)

The paper's analysis predates the public Zenodo release. If you are reproducing it from the released data,
these differences matter:

| Change in v1.0.2 | Impact on this repository |
|---|---|
| INDIP wrist unit added for all participants except `CHF5084`, `CHF5086`, `CHF5089` | **This is why v1.0.2 is required.** v1.0.0/v1.0.1 include the INDIP wrist unit for only a subset of participants, so most subjects yield no data. |
| All INDIP turning parameters removed (no validated reference definition for turns) | `Turn_Start` / `Turn_End` no longer exist. `MOBILISE_D_parsing.py` now treats them as optional and writes `turn_counts` / `turn_coverages` as `NaN`. These are diagnostic fields only — no training or inference path uses them. |
| Duplicate `InitialContact_Event` entries removed from the free-living recording, with downstream corrections | Reference stride timings, and therefore the derived labels, can differ slightly from the values used in the paper. |
| Hallway test for `PD3006` removed (misclassified surface test) | In-lab only; the free-living recording used here is unaffected. |
| Participant IDs double pseudonymized, mapping destroyed | **The exact train/test split from the paper cannot be reproduced.** `MOBILISE_D_parsing.py` re-derives a cohort-stratified split with `SEED = 42`, but participant assignment will differ, so expect metrics to differ somewhat from the published numbers. |

Full details are in `ChangeLog.txt` on the [v1.0.2 record](https://zenodo.org/records/15861907).

### Step 3: Run Preprocessing Pipeline

Run the preprocessing script with your data path:

```bash
python data_parsing/MOBILISE_D_parsing.py --input /path/to/mobilise-d/data

# Optionally specify output directory:
python data_parsing/MOBILISE_D_parsing.py --input /path/to/data --output /path/to/output
```

**Output**: Creates `data_parsing/ten_seconds_windows_overlap_9sec_0.5nan_ratio/` with:
```
ten_seconds_windows_overlap_9sec_0.5nan_ratio/
├── Train/
│   ├── acc.p              # Acceleration windows (N, 3, 300)
│   ├── gait_speed.p       # Speed labels (N,)
│   ├── gait_length.p      # Stride length labels (N,)
│   ├── cadence.p          # Cadence labels (N,)
│   ├── regularity.p       # Regularity labels (N,)
│   └── subjects.p         # Subject IDs (N,)
└── Test/
    └── ... (same structure)
```

**Preprocessing Parameters** (from `MOBILISE_D_parsing.py`):
| Parameter | Value | Description |
|-----------|-------|-------------|
| `WIN_LENGTH` | 10 sec | Window duration |
| `OVERLAP` | 9 sec | Overlap between windows |
| `TARGET_FS` | 30 Hz | Resampling frequency |
| `TEST_SIZE` | 0.25 | Train/test split ratio |
| `NAN_RATIO` | 0.5 | Max allowed NaN ratio per window |

---

## Training

### Hyperparameter Tuning

Uses [Optuna](https://optuna.org/) with 5-fold stratified cross-validation:

```bash
# For gait speed (default)
python hyperparameter_tuning.py

# For other metrics, override config:
python hyperparameter_tuning.py data.labels=gait_length.p data.max_mu=2 data.measure="stride length"
python hyperparameter_tuning.py data.labels=cadence.p data.max_mu=150 data.measure="cadence"
python hyperparameter_tuning.py data.labels=regularity.p data.max_mu=1 data.measure="regularity"
```

**Hyperparameters searched**:
| Parameter | Search Space |
|-----------|--------------|
| Learning rate | [1e-5, 5e-5, 1e-4, 5e-4, 1e-3] |
| Batch size | [128, 256, 512] |
| Weight decay | [0, 0.01, 0.1] |
| Regressor layers | [0, 1, 2] |
| Batch normalization | [True, False] |

**Output**: Best model checkpoint saved to `outputs/<metric>/.../<timestamp>/best_model.pt`

**Note**: The number of Optuna trials is set to 50 by default. Adjust via `model.num_trials=<N>` for more thorough search.

### Final Training

After hyperparameter tuning, train on the full training set:

```bash
# Update config_final_training.yaml with best hyperparameters, then:
python final_training.py
```

After tuning completes, update `conf/config_final_training.yaml` with the best hyperparameters from the log output:
```yaml
model:
  lr: <best_lr>
  batch_size: <best_batch_size>
  wd: <best_weight_decay>
  num_layers_regressor: <best_num_layers>
  batch_norm: <best_batch_norm>
```

---

## Evaluation / Inference

### Using Pre-trained Weights

Run inference with pre-trained weights:
```bash
python inference.py model.weights_path=weights/gait_speed_weights.pt
```

### Evaluate Your Trained Model

```bash
python inference.py \
    model.weights_path=outputs/gait_speed/.../final_training/final_model.pt \
    data.data_root=data_parsing/ten_seconds_windows_overlap_9sec_0.5nan_ratio/Test
```

**Metrics Reported**:
- MAE (Mean Absolute Error)
- RMSE (Root Mean Square Error)
- MAPE (Mean Absolute Percentage Error)
- R² (Coefficient of Determination)
- ICC (Intraclass Correlation Coefficient)

---

## Daily Living Analysis

For most users this is `pipelines/general.py` (see [Quick start](#quick-start)). The RUSH
MAP study has its own pipeline, which adds the study's filename conventions, per-subject
output files, resumability across a run of ~1500 recordings, and a daily
physical-activity stage:

```bash
python -m pipelines.rush --data-path /path/to/recordings --outdir results/
```

A completed subject is skipped on a later run and a failed one is recorded rather than
retried, so an interrupted run resumes instead of restarting. `--force` and
`--retry-failed` override that.

> **`RUSH/rush_pipeline.py` is deprecated.** It is the pipeline used for the paper and
> still runs, but it has five known defects listed in its module docstring -- three of
> which silently drop a subject from the output rather than reporting an error. It is
> retained as the reference implementation until the parity comparison in
> [`docs/rush_parity.md`](docs/rush_parity.md) is complete. Do not start new work
> against it.

**Output CSV includes**:
- Daily walking time (minutes)
- Daily step count
- Gait speed statistics (median, mean, std, percentiles)
- Cadence statistics
- Stride length statistics
- Stride regularity statistics
- Bout duration statistics

---

## Repository Structure

```
gait-quality/
├── gait_quality/                   # Device-agnostic core
│   ├── io/readers.py               # Every input format -> one Recording contract
│   ├── config.py                   # YAML config for the pipelines
│   ├── weights.py                  # Model construction + strict checkpoint loading
│   ├── preprocessing.py            # Calibrate, non-wear, resample, impute, trim
│   ├── detection.py                # Windows -> gait -> bouts
│   └── quality.py                  # The four metrics + step count, per bout
├── pipelines/
│   ├── general.py                  # Any device, any study
│   ├── rush.py                     # RUSH MAP: subject IDs, resumability, daily PA
│   └── config.yaml                 # Pipeline config (max_mu lives here)
├── tests/                          # 250+ tests; run with: pytest tests
├── tutorials/                      # Annotated walkthrough of the inference chain
├── docs/rush_parity.md             # Old vs new RUSH pipeline, measured
│
├── conf/                           # Hydra configs, for the TRAINING path only
├── data_parsing/
│   └── MOBILISE_D_parsing.py       # Mobilise-D preprocessing
├── dataset/                        # PyTorch datasets and augmentations
├── RUSH/rush_pipeline.py           # DEPRECATED, see pipelines/rush.py
├── weights/                        # Pre-trained model weights
├── models.py                       # Neural network architectures
├── utils.py                        # Training utilities
├── regularity.py                   # Stride regularity calculation
├── hyperparameter_tuning.py        # Optuna-based tuning
├── final_training.py               # Final model training
├── inference.py                    # Model evaluation on labelled windows
├── pyproject.toml                  # Package metadata (no dependencies, by design)
├── requirements.txt                # pip dependencies
└── environment.yml                 # conda environment
```

The training scripts keep Hydra; the inference pipelines use the plain YAML in
`pipelines/config.yaml`. `tests/test_config_agreement.py` fails if the two ever disagree
about a checkpoint path or a `max_mu`.

---

## Reproducibility

All random seeds are set for reproducibility:
- **Seed value**: 42
- **Libraries seeded**: Python `random`, NumPy, PyTorch, CUDA

To ensure identical results:
```python
from utils import set_seed
set_seed(42)
```

---

## Citation

If you use this code or ElderNet in your research, please cite:

```bibtex
@article{Brand2026Gait,
  title={Continuous Assessment of Daily-Living Gait Using Self-Supervised Learning of Wrist-Worn Accelerometer Data},
  author={Brand, Yonatan E and Buchman, Aron S and Kluge, Felix and Palmerini, Luca and Becker, Clemens and Cereatti, Andrea and Maetzler, Walter and Vereijken, Beatrix and Yarnall, Alison J and Rochester, Lynn and Del Din, Silvia and Mueller, Arne and Hausdorff, Jeffrey M and Perlman, Or},
  journal={npj Digital Medicine},
  year={2026},
  doi={10.1038/s41746-026-02528-2},
  url={https://www.nature.com/articles/s41746-026-02528-2}
}
```

---

## License

University of Oxford Academic Use License. See [LICENSE.md](LICENSE.md) for details.

Based on [ssl-wearables](https://github.com/OxWearables/ssl-wearables) from OxWearables.

---

## About this fork

`jhuwit/gait-quality` is a fork of
[`yonbrand/gait-quality`](https://github.com/yonbrand/gait-quality) that exists
for one reason: to make the upstream code installable as a library, so that the
R package [`gaitquality`](https://github.com/jhuwit/gaitquality) can obtain it
at run time with `pip`/`uv` instead of vendoring a copy of it.

The only change is in `pyproject.toml`: the top-level modules `models` and
`regularity`, and `pipelines/config.yaml`, are now included in a built wheel.
Upstream declares only the `gait_quality` and `pipelines` packages, which is
correct for its documented `pip install -e . --no-deps` workflow but leaves a
non-editable install unable to build a model.

No model code, weights, preprocessing or licence terms are changed. This fork
remains under the University of Oxford Academic Use Licence (see `LICENSE.md`):
academic, non-commercial research only.
