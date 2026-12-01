"""Config of a training run."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from config.common import DataConfig, LoaderConfig, ModelConfig
from config.preprocessing import GalleryPreprocessingConfig

# validation metrics
Metric = Literal[
    "val/loss", "val/top1", "val/mrr10", "val/top1_no_match",
    "val/mrr10_no_match",
]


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
    """Temperature and NO_MATCH threshold of the loss; saved in checkpoints."""

    initial_temperature: float = 0.07  # starting temperature (CLIP, MM-CAD)
    min_temperature: float = 0.05  # lower clamp: a smaller value is unstable
    max_temperature: float = 1.0  # upper clamp
    initial_threshold: float = 0.0  # starting NO_MATCH cosine threshold
    # cosine margin of the best positive above and best negative below it
    threshold_margin: float = 0.05
    threshold_weight: float = 1.0  # weight of the threshold term vs InfoNCE

    def __post_init__(self) -> None:
        if not -1 <= self.initial_threshold <= 1:
            raise ValueError("initial_threshold must be a cosine in [-1, 1]")
        if self.threshold_margin < 0 or self.threshold_weight < 0:
            raise ValueError("threshold_margin and threshold_weight must be nonnegative")


@dataclass
class SplitConfig:
    """Train / validation split of the labelled drawings, by part group."""

    validation_fraction: float = 0.15  # share of the drawings for validation


@dataclass
class AugmentationConfig:
    """Sample a fraction of the available unlabelled gallery parts."""

    test_labels: Path  # exclude all labelled test parts
    fraction: float = 0.2

    def __post_init__(self) -> None:
        if not 0 < self.fraction <= 1:
            raise ValueError(f"fraction must be in (0, 1], got {self.fraction}")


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
    # share of the validation drawings whose part (every copy) is hidden from
    # their candidates, so NO_MATCH is right (val/*_no_match metrics)
    no_match_fraction: float = 0.2
    augmentation: AugmentationConfig | None = None

    def __post_init__(self) -> None:
        """Checks that the NO_MATCH share is in [0, 1]."""
        if not 0 <= self.no_match_fraction <= 1:
            raise ValueError(
                "no_match_fraction must be in [0, 1], "
                f"got {self.no_match_fraction}"
            )
