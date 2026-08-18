# Test fixtures

## `real_bout.npy`

One continuous walking bout reconstructed from the parsed Mobilise-D TVS test set —
participant `PD_4010`, bout 16, stitched from 1619 consecutive overlapping windows.

| | |
|---|---|
| shape | `(48840, 3)` float32 |
| sampling rate | 30 Hz |
| duration | 27.13 min |
| units | *g* (median magnitude 1.0246) |
| size | 0.59 MB |
| md5 | `1dfb1b35cd573d9efbfc10509282316f` |

Regenerate with:

```bash
python tests/fixtures/make_fixtures.py
```

The script is deterministic — no sampling, no RNG — so a rerun on the same parsed dataset
reproduces the md5 above. It requires
`data_parsing/ten_seconds_windows_overlap_9sec_0.5nan_ratio/Test`, which is gitignored.

### Is this file committed?

Currently **no** — it is gitignored. Not because it may not be: the TVS v1.0.2 release
([10.5281/zenodo.15861907](https://doi.org/10.5281/zenodo.15861907)) is CC BY 4.0, which
permits redistributing a derived excerpt with attribution, and `examples/toy_wrist.csv.gz`
is exactly that: a different 13-minute excerpt (samples 6000–84000) of the same `PD4010`
recording this bout was cut from (samples 390954–553807). Anything an external researcher
needs a real signal for is served by `examples/`, so this fixture stays local and the
suite keeps working either way — `tests/conftest.py` does not assume an answer:

1. use `tests/fixtures/real_bout.npy` if present;
2. otherwise regenerate it from the parsed dataset, if that is present;
3. otherwise skip the tests that need it.

On a fresh clone the tests that use it therefore skip, and only the synthetic-signal ones
run. To commit it instead, drop its line from `.gitignore` and record the attribution
alongside the one in `examples/README.md`.
