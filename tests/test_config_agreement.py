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

from gait_quality.config import load_config
from utils import get_config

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

    assert pipeline_block[field] == rush_block[field], (
        f"{name}.{field}: pipelines/config.yaml has {pipeline_block[field]!r}, "
        f"conf/config_rush.yaml has {rush_block[field]!r}. These must match; changing one "
        f"without the other means the two pipelines silently produce different numbers."
    )


@pytest.mark.parametrize("name", SHARED_MODELS)
def test_checkpoint_path_resolves(pipeline_cfg, repo_root, name):
    path = repo_root / pipeline_cfg.models[name].trained_model_path
    assert path.exists(), f"{name}: {path} does not exist"
