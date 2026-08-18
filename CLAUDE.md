# CLAUDE.md - ElderNet Gait Quality Estimation

## Project Overview

ElderNet is a deep learning system for gait quality estimation from wrist-worn accelerometer data, optimized for older adults. It uses self-supervised learning (SSL) pre-trained on UK Biobank data and fine-tuned on RUSH Memory and Aging Project data.

**Gait metrics estimated:**
- Gait Speed (0-2 m/s)
- Stride Length (0-2 m)
- Cadence (0-150 steps/min)
- Stride Regularity (0-1)
- Step Count (0-25 steps per 10-second window)

## Project Structure

```
gait_quality/                  # Device-agnostic core, shared by both pipelines
├── io/readers.py              # Any input format -> Recording{acc in g, fs, start_time}
├── config.py                  # Plain YAML config with dot access (pipelines only)
├── weights.py                 # build_model + strict load_weights (raises on mismatch)
├── preprocessing.py           # Calibrate, non-wear, resample, validate, impute, trim
├── detection.py               # Windows -> gait/non-gait -> merged bouts
└── quality.py                 # Four metrics + step count, per window and per bout

pipelines/
├── general.py                 # Any device, any study: the supported entry point
├── rush.py                    # RUSH MAP: subject IDs, resumability, daily PA
└── config.yaml                # Inference config; max_mu lives here

examples/                      # Committed reproducibility check, redistributed CC BY 4.0
├── toy_wrist.csv.gz           # 13 min of TVS wrist acc (PD4010), 100 Hz, in g
├── expected/                  # What pipelines/general.py produced from it, on CPU
└── make_toy_example.py        # Deterministic regeneration from the TVS download

tests/                         # 250+ tests. Run: pytest tests -q
├── fixtures/                  # Synthetic inputs, golden signatures; real_bout.npy is
│                              #   gitignored (Mobilise-D participant data)
docs/rush_parity.md            # Old vs new RUSH pipeline, measured

conf/                          # Hydra configs -- TRAINING path only
├── config_hyp.yaml            # Hyperparameter tuning
├── config_final_training.yaml # Final training
├── config_inference.yaml      # Inference on labelled windows
├── config_rush.yaml           # Legacy RUSH pipeline config
└── models_config.txt          # Best model configs & weight paths

data_parsing/MOBILISE_D_parsing.py   # Mobilise-D dataset preparation
dataset/                             # PyTorch datasets and augmentations
RUSH/rush_pipeline.py                # DEPRECATED -- see pipelines/rush.py

weights/                       # Pre-trained model weights
├── ssl_ukb_weights.mdl        # UK Biobank SSL pre-trained
├── ssl_eldernet_weights.mdl   # ElderNet SSL pre-trained
├── gait_speed_weights.pt      # max_mu 2.0  (m/s)
├── gait_length_weights.pt     # max_mu 2.0  (m)
├── cadence_weights.pt         # max_mu 150  (steps/min)
├── regularity_weights.pt      # max_mu 1.0  (unitless)
├── step_count_weights.pt      # max_mu 25   (steps per 10 s window)
└── gait_detection_weights.pt  # 128-d embedding, 2-class

models.py                      # Neural network architectures
utils.py                       # Training utilities, datasets, helpers
regularity.py                  # Signal-processing gait regularity
hyperparameter_tuning.py       # Optuna-based hyperparameter optimization
final_training.py              # Model training with best hyperparameters
inference.py                   # Model testing on labelled windows
```

## Commands

### Running the models on data

```bash
# Any supported device: .cwa .gt3x .bin .mat .npy .csv (+ .gz)
python -m pipelines.general --input recording.cwa --outdir results/
python -m pipelines.general --input recording.npy --fs 100 --outdir results/

# RUSH MAP (resumable; skips completed subjects)
python -m pipelines.rush --data-path /path/to/recordings --outdir results/

# Reproducibility check on the committed toy recording -> 6 bouts, 7.8 min walking
python -m pipelines.general --input examples/toy_wrist.csv.gz --fs 100 --device cpu \
       --outdir /tmp/toy
```

Reading .cwa/.gt3x/.bin needs a Java runtime on PATH -- actipy shells out to it.

### Tests

```bash
pytest tests -q          # ~250 tests; those needing the parsed dataset skip without it
```

### Training Pipeline

```bash
# 1. Hyperparameter tuning
python hyperparameter_tuning.py

# 2. Final training with best config
python final_training.py

# 3. Inference/testing on labelled windows
python inference.py
```

### Data Preparation

```bash
# Prepare Mobilise-D dataset
python data_parsing/MOBILISE_D_parsing.py --input /path/to/data
```

### Hydra Configuration Overrides (training only)

```bash
python hyperparameter_tuning.py data.labels=gait_speed.p data.cohort=TVS
python final_training.py model.batch_size=256 model.lr=0.0001
python inference.py model.weights_path=outputs/gait_speed/final_model.pt
```

## Tech Stack

- **PyTorch 2.0.1** - Deep learning framework
- **Hydra 1.3.2** - Configuration management
- **Optuna 3.6.1** - Hyperparameter optimization
- **NumPy, SciPy, Pandas** - Scientific computing
- **scikit-learn** - ML utilities and metrics
- **actipy** - Device file reading and accelerometer preprocessing (needs a JRE for
  .cwa/.gt3x/.bin)
- **pytest** - Test suite
- **Python 3.10**

## Code Conventions

### Naming
- `mtl` = multi-task learning, `ssl` = self-supervised learning, `fc` = fully connected
- Boolean flags: `is_regression`, `is_classification`, `is_mtl`, `is_simclr`, `is_dense`
- Hyperparameters: `lr` (learning rate), `wd` (weight decay)
- Data: `acc` (acceleration), `gait_speed`, `cadence`, `gait_length`, `regularity`

### Key Classes (models.py)
- `Resnet` - ResNet-18 feature extractor with configurable heads
- `ElderNet` - Wraps ResNet with additional FC layers for older adults
- `Regressor` - Multi-layer regression head (sigmoid output scaled by `max_mu`)
- `Classifier` - Binary/multi-class classification head
- `LinearLayers` - 3-layer FC network for feature transformation
- `ContrastiveLoss` - SimCLR-style contrastive loss for SSL

### Key Functions (utils.py)
- `load_data()` - Load and preprocess dataset
- `train_epoch()` / `val_epoch()` - Training/validation loops
- `EarlyStopping` - Early stopping callback
- Dataset classes: `AccDataset`, `MTLAccDataset`

### Architecture Patterns
- Transfer learning: SSL pre-trained models frozen during fine-tuning
- Stratified sampling by cohort across train/val splits
- 10-second windows (300 samples at 30 Hz) with 9-second overlap
- Sigmoid activation scaled to metric-specific ranges via `max_mu`

### Data Processing
- 30 Hz sampling rate
- Optional bandpass filtering (0.2-14 Hz)
- Axis rotation and switching for augmentation

## Configuration

### Model Config Example (from models_config.txt)

```yaml
gait_speed:
  net: ElderNet
  feature_vector_size: 128
  is_regression: True
  num_layers_regressor: 0
  batch_norm: False
  pretrained: True
  max_mu: 2.0  # Output range [0, 2.0] m/s

cadence:
  max_mu: 150  # must equal the value cadence_weights.pt was TRAINED with; 160 inflates
               # every prediction by 6.7%. It is not stored in the checkpoint.
  num_layers_regressor: 1
  batch_norm: True

step_count:
  max_mu: 25   # ditto for step_count_weights.pt. Steps per 10 s window, not per minute
  num_layers_regressor: 1
  batch_norm: True
```

**`max_mu` is a hard multiplier, not a hint.** Every regression head ends in
`max_mu * sigmoid(x)`, and the value lives in config rather than in the checkpoint, so
nothing validates the two against each other. Two wrong values have shipped. Correlation
cannot catch this -- Pearson r is scale-invariant -- so `tests/test_metric_accuracy.py`
asserts absolute error instead, and separately asserts that both historical wrong values
still breach their thresholds.

`gait_detection` uses a **128-d** embedding (`feature_vector_size: 128`). An earlier
released checkpoint used 50; the two are not interchangeable.

### Training Config Defaults
- Epochs: 100
- Warmup epochs: 5
- Early stopping patience: 5
- Window: 10 seconds (300 samples)
- Overlap: 9 seconds

## Workflow

1. **Data Preparation** - `MOBILISE_D_parsing.py` converts raw data to 10-sec windows
2. **Hyperparameter Tuning** - `hyperparameter_tuning.py` runs Optuna with k-fold CV
3. **Final Training** - `final_training.py` trains on full data with best params
4. **Inference** - `inference.py` evaluates on test data
5. **Daily Living** - `pipelines/general.py` for any device, `pipelines/rush.py` for
   RUSH MAP. Both sit on the `gait_quality` core, so the detection and estimation code
   is shared and cannot silently diverge -- though their defaults still differ (e.g.
   `general.py` relaxes wear-time validation for short recordings), so outputs are not
   guaranteed identical. `RUSH/rush_pipeline.py` is deprecated.

## License

University of Oxford Academic Use License - restricted to academic, non-commercial research. Based on [ssl-wearables](https://github.com/OxWearables/ssl-wearables).
