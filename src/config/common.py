"""Config sections shared by the entrypoints, and the config parser.

A config is a dataclass. It is read from a YAML file given with `--config`,
then single fields can be changed with `--field.path value`, for example:

    --config configs/train.yml --model.lora_rank 8 --epochs 30

Values given on the command line win over the file. Use `null` for None.
Absolute paths stay as they are; relative paths are relative to the folder
the code runs in (the current folder locally, the volume root on Modal).
"""

from dataclasses import dataclass
from pathlib import Path

from jsonargparse import auto_cli


@dataclass
class ModelConfig:
    """Settings of the two encoders; also saved in each checkpoint."""

    image_backbone: str = "base"  # DINOv3 size, a key of DINOV3_MODELS
    cad_backbone: str = "base"  # MM-CAD checkpoint, a key of CAD_CHECKPOINTS
    lora_rank: int = 16  # rank of the low-rank update
    lora_alpha: int = 32  # scaling factor of the low-rank update
    lora_dropout: float = 0.1  # dropout on the adapter input
    shared_dim: int = 256  # size of the shared space
    image_size: int = 768  # drawing input side, a multiple of 16


@dataclass
class DataConfig:
    """Labelled drawings and the preprocessed gallery."""

    labels: Path  # labels CSV (drawing_id, space-separated part_ids)
    drawings_dir: Path  # drawing PNGs of those labels
    geometry_dir: Path  # preprocessed gallery .npz files


@dataclass
class LoaderConfig:
    """Batching of the data loaders."""

    batch_size: int = 32  # items per batch
    num_workers: int = 8  # worker processes that load the items


def parse_config[ConfigT](config_class: type[ConfigT]) -> ConfigT:
    """Builds a config from `--config file.yml` and `--field.path` overrides.

    Args:
        config_class: config dataclass to build.

    Returns:
        The config. A missing required field, a value of the wrong type or
        settings that do not fit together stop the program with an error.
    """
    try:
        return auto_cli(config_class, as_positional=False)
    # raised by a config's __post_init__ check
    except ValueError as error:
        raise SystemExit(f"error: {error}") from error
