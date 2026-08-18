"""Device-agnostic core for ElderNet gait analysis.

The pipelines in ``pipelines/`` are thin shells over this package: read a recording,
preprocess it, detect walking bouts, estimate gait quality. Nothing here knows about the
RUSH file layout or any other study's conventions.
"""

__all__ = ["config", "io", "weights"]
