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
    # share of the drawings whose part (every copy) is hidden from their
    # candidates, so NO_MATCH is right; also scores the NO_MATCH cutoff of
    # the checkpoint (None: no NO_MATCH scoring)
    no_match_fraction: float | None = None
    seed: int = 42  # seed of the drawings whose part is hidden

    def __post_init__(self) -> None:
        """Checks that the NO_MATCH share is in [0, 1]."""
        fraction: float | None = self.no_match_fraction
        if fraction is not None and not 0 <= fraction <= 1:
            raise ValueError(
                f"no_match_fraction must be in [0, 1], got {fraction}"
            )
