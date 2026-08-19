# Toy example: check that your installation reproduces our numbers

A 13-minute wrist recording and the outputs it produced here. Run the pipeline on it and
diff against `expected/`; if the numbers match, your environment is estimating gait the
way ours does. If they do not, the difference is in your installation, not in your data.

```bash
python -m pipelines.general --input examples/toy_wrist.csv.gz --fs 100 \
       --device cpu --outdir /tmp/toy
```

The run should report:

```
INFO 488/771 windows gait -> 6 bouts totalling 470 s
INFO   6 bouts, 7.8 min walking
```

To diff the outputs automatically:

```bash
pytest tests/test_example_reproduction.py -q     # ~15 s
```

That test runs the command above and compares all three output files against
`expected/`. It is part of the normal `pytest tests -q` run.

## The recording

| | |
|---|---|
| source | Mobilise-D Technical Validation Study (TVS) dataset, v1.0.2 |
| record | [10.5281/zenodo.15861907](https://doi.org/10.5281/zenodo.15861907) |
| licence | CC BY 4.0 — which is what permits this excerpt to be redistributed here |
| participant | `PD4010`, free-living recording, INDIP **left wrist** unit |
| excerpt | samples `[6000, 84000)` of 881451, at the unit's native 100 Hz |
| duration | 13.00 min, 78000 samples |
| units | *g* (median magnitude 1.0046) |
| columns | `time,x,y,z` |
| size | 1.14 MB gzipped |
| md5 | `cc1e841348a5b060af2da9d81c486248` |

The range was chosen for its mix, not for clean gait: it contains ten INDIP reference
walking bouts separated by real non-walking, so bout detection has to do actual work. A
slice of continuous walking would pass a broken bout merger.

**The source recording is the published one, not a pre-release copy.** `PD.zip` in the
Zenodo record stores `PD/4010/Free-living/data.mat` as 501771931 bytes with CRC32
`6d38b60f`, and the file this excerpt was cut from matches both. Check your own download
without unzipping 9.6 GB:

```python
import zipfile
info = zipfile.ZipFile("PD.zip").getinfo("PD/4010/Free-living/data.mat")
print(info.file_size, format(info.CRC, "08x"))   # 501771931 6d38b60f
```

This matters because participant IDs were re-pseudonymized for the public release: the
paper's analysis predates it, and the ID mapping was destroyed. `PD4010` is a v1.0.2
identity and means nothing in the earlier data.

**The timestamps are synthetic.** They start at `2020-01-01 00:00:00` and step by 10 ms.
The real recording date is in the TVS release for anyone who needs it; nothing downstream
uses it beyond filling `start_time`, and a fixed value keeps that column stable.

**CSV, not `.cwa`, on purpose.** Reading device binaries needs actipy plus a Java runtime,
so a mismatch there would be ambiguous — your JRE or our model? A CSV still exercises the
whole pipeline (read → calibrate → resample to 30 Hz → detect → estimate) with no external
binaries involved.

### Attribution

CC BY 4.0 requires attribution. If you use this excerpt, cite the dataset:

> Del Din, S. et al. (2025). *Mobilise-D Technical Validation Study (TVS) dataset*
> (Version V1.0.2) [Data set]. Zenodo. https://doi.org/10.5281/zenodo.15861907

The excerpt is unmodified sensor data apart from being cut to the sample range above,
written as CSV, and rounded to 1e-6 g — far below the sensor noise floor.

### Regenerating it

Only needed if the sample range or format changes; the committed file is what the tests
use.

```bash
python examples/make_toy_example.py --tvs-root /path/to/extracted/cohorts
```

The script is deterministic — fixed participant, fixed sample range, no RNG, and a gzip
header with neither mtime nor filename — so a rerun on the same TVS release reproduces the
md5 above byte for byte. It needs `scipy` and `pandas` only; the TVS recordings are MATLAB
v5 structs, so no HDF5, Java or actipy is involved.

## The expected outputs

| file | contents |
|---|---|
| `expected/toy_wrist_windows.csv` | 416 rows, one per 10-second walking window |
| `expected/toy_wrist_bouts.csv` | 6 rows, one per detected bout, median of each metric |
| `expected/summary.csv` | 1 row: walking time, bout count, and per-metric median/p10/p90 |

Detected bouts, against the INDIP reference bouts that overlap them:

| bout | start | duration | reference bout it corresponds to | gait speed |
|---|---|---|---|---|
| 1 | 0:20 | 19 s | 22.8–42.4 s | 0.73 m/s |
| 2 | 0:50 | 292 s | 46.7–55.6 s and 71.7–339.3 s, merged | 1.11 m/s |
| 3 | 6:27 | 72 s | 388.6–454.4 s | 0.95 m/s |
| 4 | 9:06 | 35 s | 538.3–578.1 s | 0.97 m/s |
| 5 | 9:50 | 12 s | 591.3–599.7 s | 1.07 m/s |
| 6 | 10:55 | 40 s | 650.2–696.6 s | 0.35 m/s |

7.83 min of detected walking against 8.10 min of reference walking, over six bouts rather
than ten — two short bouts were merged into their neighbours and two 5–9 s ones were
missed, which is what a 10-second minimum bout duration does. This is a reproducibility
fixture, not a validation study: it says nothing about accuracy beyond the fact that
detection is finding walking roughly where the reference says walking is.

## Reference environment

The committed outputs were produced with:

| | |
|---|---|
| Python | 3.10.13 |
| torch | 2.0.1+cu117, running on **CPU** |
| numpy / pandas / scipy | 1.26.4 / 2.3.2 / 1.13.1 |
| actipy | 3.7.0 |
| platform | Windows 10 (10.0.19045) |

Checkpoints, first 12 hex of each md5 — if your metrics are off by a constant factor,
check these and the `max_mu` values in `pipelines/config.yaml` first:

| checkpoint | md5 |
|---|---|
| `gait_detection_weights.pt` | `5dbb8993d684` |
| `gait_speed_weights.pt` | `4e996e9faf12` |
| `cadence_weights.pt` | `94d7577cb96c` |
| `gait_length_weights.pt` | `ffd75cd676b8` |
| `regularity_weights.pt` | `e89dd6829145` |
| `step_count_weights.pt` | `67dd3051005b` |

## How the comparison is judged, and why not exactly

`tests/test_example_reproduction.py` compares two different things two different ways:

- **Structure — exactly.** Bout boundaries, `n_windows`, and the exact set of window
  `start_sample`s. Detection thresholds a classifier, so a window that flips class moves a
  bout edge and changes that bout's median *discretely*. A pure numeric tolerance would
  hide exactly the regression worth catching.
- **Values — within `rtol=1e-4, atol=1e-4`.** float32 inference differs in the last bits
  across torch builds, BLAS backends, and CPU vs GPU. On a 100 steps/min cadence that
  tolerance is 0.01 steps/min: far tighter than anything physiologically meaningful, loose
  enough to survive a different build.

Bit-identical output is not guaranteed and is not asserted. **Use `--device cpu`**: the
reference outputs are CPU outputs, and a GPU run of the same build will differ in the last
bits — usually within tolerance, but the structural assertions are the ones that would
break first if a borderline window flips.

## Three things this clip does that a full recording does not

1. **Gravity calibration is skipped**, and the run says so:
   `Skipping calibration: Insufficient stationary samples: 0 < 50` followed by
   `Gravity calibration FAILED (CalibOK=0)`. Autocalibration needs stationary periods in
   several orientations, and 13 minutes that are 62% walking do not contain them. The
   INDIP unit is factory-calibrated (median magnitude 1.0046 g), so the data is usable;
   `calibration_ok` is `0` in `summary.csv` and that is the expected value here, not a
   failure to chase.
2. **Wear-time validation is off.** `--nonwear auto` disables it below 72 h, otherwise a
   short clip would be rejected outright and produce nothing. Calibration and resampling
   still run.
3. **The static pre-filter's Otsu threshold is computed over whatever you pass in.** These
   outputs are valid for this exact excerpt only — they are not the rows you would get by
   running the full recording and cutting out the same 13 minutes.
