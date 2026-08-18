"""The two config systems must not drift apart.

The training scripts use Hydra (conf/config_rush.yaml); the inference pipelines use plain
YAML (pipelines/config.yaml). That split is deliberate -- see gait_quality/config.py --
but it duplicates the model settings, and duplicated settings drift.

The fields checked here are the ones where drift is silent and expensive:

    max_mu                  a hard multiplier on every prediction; wrong value = wrong
                            numbers with no error (this is how cadence 160 and
                            step_count 30 shipped)
    feature_vector_size     wrong value = checkpoint fails to load, or loads partially
    num_layers_regressor    same
    batch_norm              same
    trained_model_path      the two configs must point at the same checkpoint

Fields that legitimately differ (max_var, name_start_idx, Hydra-only plumbing) are not
compared.
"""

import pytest

from pathlib import Path

from gait_quality.config import load_config
from utils import get_config

REPO_ROOT = Path(__file__).resolve().parents[1]

SHARED_MODELS = ["gait_detection", "step_count", "gait_speed",
                 "cadence", "gait_length", "regularity"]

# field -> whether every model is expected to define it
SHARED_FIELDS = {
    "trained_model_path": True,
    "feature_vector_size": True,
    "max_mu": False,              # classifiers have none
    "num_layers_regressor": False,
    "batch_norm": False,
}


@pytest.fixture(scope="module")
def pipeline_cfg():
    return load_config()


def test_same_models_in_both_configs(pipeline_cfg, rush_cfg):
    pipeline_models = set(pipeline_cfg.models.keys())
    assert pipeline_models == set(SHARED_MODELS), (
        f"pipelines/config.yaml defines {sorted(pipeline_models)}, expected "
        f"{sorted(SHARED_MODELS)}"
    )
    for name in SHARED_MODELS:
        assert get_config(rush_cfg, model_type=name) is not None


@pytest.mark.parametrize("name", SHARED_MODELS)
@pytest.mark.parametrize("field", list(SHARED_FIELDS))
def test_field_agrees(pipeline_cfg, rush_cfg, name, field):
    pipeline_block = pipeline_cfg.models[name]
    rush_block = get_config(rush_cfg, model_type=name)

    in_pipeline = field in pipeline_block
    in_rush = field in rush_block

    if not in_pipeline and not in_rush:
        pytest.skip(f"{name} defines no {field} in either config")

    if SHARED_FIELDS[field]:
        assert in_pipeline and in_rush, (
            f"{name}.{field} is required but present in "
            f"{'pipelines' if in_pipeline else 'conf'} only"
        )
    else:
        assert in_pipeline == in_rush, (
            f"{name}.{field} is defined in "
            f"{'pipelines/config.yaml' if in_pipeline else 'conf/config_rush.yaml'} "
            f"but not the other -- one of them is wrong about this model's architecture."
        )

    pipeline_value, rush_value = pipeline_block[field], rush_block[field]

    if field == "trained_model_path":
        # load_config anchors these to the repository root, so compare the checkpoints
        # they identify rather than how each file happens to spell the path.
        from pathlib import Path as _Path
        pipeline_value = _Path(pipeline_value).resolve()
        rush_value = (REPO_ROOT / rush_value).resolve()

    assert pipeline_value == rush_value, (
        f"{name}.{field}: pipelines/config.yaml has {pipeline_value!r}, "
        f"conf/config_rush.yaml has {rush_value!r}. These must match; changing one "
        f"without the other means the two pipelines silently produce different numbers."
    )


@pytest.mark.parametrize("name", SHARED_MODELS)
def test_checkpoint_path_resolves(pipeline_cfg, repo_root, name):
    path = repo_root / pipeline_cfg.models[name].trained_model_path
    assert path.exists(), f"{name}: {path} does not exist"


def test_checkpoint_paths_are_absolute_after_loading(pipeline_cfg):
    """Relative paths in the file, absolute after load: the config must not depend on cwd.

    A relative trained_model_path only resolves when the process happens to be running
    from the repository root, which has already broken both the test suite and an
    analysis script.
    """
    from pathlib import Path
    for name, block in pipeline_cfg.models.items():
        path = Path(block.trained_model_path)
        assert path.is_absolute(), f"{name}: {path} is relative"
        assert path.exists(), f"{name}: {path} does not exist"


def test_config_loads_from_any_working_directory(tmp_path, monkeypatch):
    from gait_quality.config import load_config
    monkeypatch.chdir(tmp_path)
    cfg = load_config()
    from pathlib import Path
    assert Path(cfg.models.cadence.trained_model_path).exists()


def test_config_outside_the_repo_still_finds_the_checkpoints(tmp_path):
    """Model paths anchor at the repository root, not at the config file's location."""
    import shutil
    from pathlib import Path as _P

    from gait_quality.config import load_config

    external = tmp_path / "my_config.yaml"
    shutil.copy(REPO_ROOT / "pipelines" / "config.yaml", external)

    cfg = load_config(external)
    assert _P(cfg.models.cadence.trained_model_path).exists()


def test_a_malformed_models_block_is_rejected_clearly(tmp_path):
    from gait_quality.config import load_config

    path = tmp_path / "bad.yaml"
    path.write_text("models:\n  cadence: 42\n", encoding="utf-8")
    with pytest.raises(ValueError, match="must be a mapping"):
        load_config(path)


def test_a_config_without_models_loads(tmp_path):
    from gait_quality.config import load_config

    path = tmp_path / "nomodels.yaml"
    path.write_text("pipeline:\n  resampled_hz: 30\n", encoding="utf-8")
    assert load_config(path).pipeline.resampled_hz == 30
