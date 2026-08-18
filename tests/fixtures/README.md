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

**Decide before publishing.** It is derived from the Mobilise-D Technical Validation Study
dataset, which carries its own Zenodo terms — separate from this repository's Oxford
software licence. Committing it redistributes a slice of clinical-study participant data.

`tests/conftest.py` does not assume either answer:

1. use `tests/fixtures/real_bout.npy` if present;
2. otherwise regenerate it from the parsed dataset, if that is present;
3. otherwise skip the tests that need it.

So the suite works whether the file is committed, generated locally, or absent. If it is
**not** committed, add `tests/fixtures/real_bout.npy` to `.gitignore`; the tests that use it
then skip on a fresh clone, and only the synthetic-signal tests run.
