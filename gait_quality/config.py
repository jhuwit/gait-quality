"""Plain YAML config with attribute access.

The training scripts stay on Hydra -- it earns its place there, composing sweeps and
managing run directories. The inference pipelines do not need any of that, and Hydra's
``@hydra.main`` decorator actively gets in the way: it takes over ``sys.argv``, changes
the working directory, and makes a pipeline awkward to call as a library function.

So the pipelines read a single YAML file through this module instead. Two config systems
in one repository is a real cost, paid down by tests/test_config_agreement.py, which
fails if the shared model settings ever drift apart.
"""

from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO_ROOT / "pipelines" / "config.yaml"


class Config(dict):
    """A dict whose keys are also attributes, applied recursively to nested dicts."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        for key, value in self.items():
            if isinstance(value, dict):
                self[key] = Config(value)
            elif isinstance(value, list):
                self[key] = [Config(v) if isinstance(v, dict) else v for v in value]

    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError:
            raise AttributeError(
                f"No config key {key!r}. Available: {sorted(self.keys())}"
            ) from None

    def __setattr__(self, key, value):
        self[key] = Config(value) if isinstance(value, dict) else value

    def __delattr__(self, key):
        try:
            del self[key]
        except KeyError:
            raise AttributeError(f"No config key {key!r}") from None


def load_config(path=None) -> Config:
    """Load a pipeline config. Defaults to pipelines/config.yaml.

    Checkpoint paths are resolved relative to the repository root rather than the working
    directory. Writing them relative in the file keeps it readable, but leaving them
    relative at load time means the config only works when run from one directory -- a
    trap that has already caught both the test suite and an analysis script.
    """
    path = Path(path) if path is not None else DEFAULT_CONFIG
    if not path.exists():
        raise FileNotFoundError(f"Config not found: {path}")

    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    if not isinstance(raw, dict):
        raise ValueError(f"{path} must contain a YAML mapping, got {type(raw).__name__}")

    cfg = Config(raw)
    _resolve_model_paths(cfg, REPO_ROOT)
    return cfg


def _resolve_model_paths(cfg: Config, root: Path) -> None:
    """Make every relative trained_model_path absolute, anchored at ``root``.

    ``root`` is the repository root, derived from this module's location -- deliberately
    not from the config file's own path, so a config kept outside pipelines/ still finds
    the checkpoints in weights/.
    """
    models = cfg.get("models") or {}
    for name, block in models.items():
        if not hasattr(block, "get"):
            raise ValueError(
                f"models.{name} must be a mapping of settings, got "
                f"{type(block).__name__}: {block!r}"
            )
        stored = block.get("trained_model_path")
        if stored and not Path(stored).is_absolute():
            block["trained_model_path"] = str((root / stored).resolve())


def model_config(cfg: Config, name: str) -> Config:
    """One model's block, with a clear error listing what is available."""
    try:
        return cfg.models[name]
    except KeyError:
        raise KeyError(
            f"No model {name!r} in config. Available: {sorted(cfg.models.keys())}"
        ) from None
