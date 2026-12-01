"""Config of an inference run: predictions CSV for drawing PNGs."""

from dataclasses import dataclass, field
from pathlib import Path

from config.common import LoaderConfig


@dataclass
class InferenceConfig:
    """Drawings, gallery, trained checkpoint and output CSV."""

    input: Path  # one drawing PNG or a folder of PNGs
    geometry_dir: Path  # preprocessed gallery .npz files
    checkpoint: Path  # epoch_XXX.pt or best.pt
    output: Path = Path("prediction.csv")  # predictions CSV
    loader: LoaderConfig = field(default_factory=LoaderConfig)
