"""Config of the label augmentation with unlabelled gallery parts."""

from dataclasses import dataclass
from pathlib import Path


@dataclass
class AugmentationConfig:
    """Labels CSV to augment, labels to leave out, gallery and output CSV."""

    labels: Path  # training labels CSV (drawing_id, space-separated part_ids)
    test_labels: Path  # test labels CSV: its parts are never added
    gallery_dir: Path  # STEP files of the gallery
    output: Path  # augmented labels CSV; may be the labels CSV itself
    fraction: float = 0.1  # share of the unlabelled parts to add, in (0, 1]
    seed: int = 42  # seed of the random sample

    def __post_init__(self) -> None:
        """Checks that the fraction is in (0, 1]."""
        if not 0 < self.fraction <= 1:
            raise ValueError(
                f"fraction must be in (0, 1], got {self.fraction}"
            )
