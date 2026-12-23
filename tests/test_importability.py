"""What a plain `import` of the inference path is allowed to require.

What this guards, and why it bites outside a developer checkout:

  * ``models`` is reached from ``gait_quality.weights``, so building a model
    must not drag in the analysis and plotting stack. It used to, through a
    deferred ``from utils import set_seed`` inside ``weight_init``.

Each test runs in a subprocess, because what is being checked is what a fresh
interpreter ends up with in sys.modules.
"""

import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

HEAVY = ("matplotlib", "seaborn", "sklearn", "pingouin")


def run(code, **env_overrides):
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT)
    for key, value in env_overrides.items():
        if value is None:
            env.pop(key, None)
        else:
            env[key] = value
    return subprocess.run([sys.executable, "-c", code], capture_output=True,
                          text=True, env=env, cwd=REPO_ROOT)


def test_building_a_model_does_not_import_the_plotting_stack():
    done = run(f"""
import sys
import torch.nn as nn
from models import weight_init

class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = nn.Linear(4, 4)

weight_init(Tiny())
heavy = [name for name in {HEAVY!r} if name in sys.modules]
assert not heavy, heavy
assert "utils" not in sys.modules
""")
    assert done.returncode == 0, done.stderr
