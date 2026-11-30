"""Config of a test or calibration run: a checkpoint and labelled drawings."""

from dataclasses import dataclass, field
from pathlib import Path

from config.common import DataConfig, LoaderConfig


@dataclass
class EvaluationConfig:
    """Checkpoint and the labelled drawings to test or calibrate it on.

    Each drawing is scored against the parts listed in the same CSV.
    Calibration adds the NO_MATCH threshold to the checkpoint file.
    """

    data: DataConfig  # labelled drawings and the preprocessed gallery
    checkpoint: Path  # epoch_XXX.pt or best.pt
    loader: LoaderConfig = field(default_factory=LoaderConfig)


@dataclass
class TestConfig(EvaluationConfig):
    """Checkpoint, labelled drawings and the candidate parts of a test."""

    # rank every part in data.geometry_dir, not only the parts of the CSV
    full_gallery: bool = False
