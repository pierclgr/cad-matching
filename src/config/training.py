"""Config of a training run."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from config.common import DataConfig, LoaderConfig, ModelConfig
from config.preprocessing import GalleryPreprocessingConfig

Metric = Literal["val/loss", "val/top1", "val/mrr10"]  # validation metrics
CalibratedCheckpoint = Literal["best", "last"]  # best.pt or last epoch


@dataclass
class OptimizerConfig:
    """AdamW and the learning-rate schedule."""

    learning_rate: float = 1e-4  # LoRA adapters and projection heads
    weight_decay: float = 0.01  # LoRA adapters and projection heads
    # loss temperature, as in MM-CAD stage 1
    temperature_learning_rate: float = 1e-3
    warmup_fraction: float = 0.1  # share of the steps with a linear warmup
    gradient_clip_norm: float = 1.0  # max global norm of the gradients


@dataclass
class LossConfig:
    """Temperature of the loss; also saved in each checkpoint."""

    initial_temperature: float = 0.07  # starting temperature (CLIP, MM-CAD)
    min_temperature: float = 0.05  # lower clamp: a smaller value is unstable
    max_temperature: float = 1.0  # upper clamp


@dataclass
class SplitConfig:
    """Train / validation split of the labelled drawings, by part group."""

    validation_fraction: float = 0.15  # share of the drawings for validation


@dataclass
class TrainCalibrationConfig:
    """NO_MATCH calibration at the end of training, on the validation set."""

    checkpoint: CalibratedCheckpoint = "best"  # gets the threshold


@dataclass
class TrainConfig:
    """All the settings of a training run."""

    data: DataConfig  # labelled drawings, split into train and validation
    output_dir: Path  # checkpoints, config.yml and TensorBoard logs
    # STEP files without an .npz in data.geometry_dir are preprocessed into it
    # before training (None: no preprocessing)
    preprocessing: GalleryPreprocessingConfig | None = None
    model: ModelConfig = field(default_factory=ModelConfig)
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    split: SplitConfig = field(default_factory=SplitConfig)
    # seed of all the randomness: split, initial weights, batch order, random
    # copy and pose of each item, dropout
    seed: int = 42
    loader: LoaderConfig = field(default_factory=LoaderConfig)
    epochs: int = 20  # maximum number of epochs
    best_metric: Metric | None = "val/mrr10"  # of best.pt (None: no best.pt)
    # None: no early stopping
    early_stopping_metric: Metric | None = "val/mrr10"
    patience: int = 5  # epochs without improvement before early stopping
    limit: int | None = None  # use only the first N drawings (smoke runs)
    # encoders in bfloat16 during training (about half the activation memory);
    # weights, optimizer and loss stay in float32
    bf16: bool = False
    # validation ranks every part in data.geometry_dir, not only the
    # validation parts (the val/ metrics become full-gallery scores)
    full_gallery: bool = False
    calibration: TrainCalibrationConfig | None = None  # None: no calibration

    def __post_init__(self) -> None:
        """Checks the settings that depend on each other.

        Raises:
            ValueError: if calibration asks for best.pt but best.pt is off.
        """
        if (
            self.calibration is not None
            and self.calibration.checkpoint == "best"
            and self.best_metric is None
        ):
            raise ValueError(
                "calibration.checkpoint is 'best' but best_metric is null "
                "(no best.pt): set best_metric or calibration.checkpoint: last"
            )
