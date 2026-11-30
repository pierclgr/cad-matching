"""Trains the drawing and CAD encoders from a config file.

With a preprocessing section, STEP files without an .npz in
`data.geometry_dir` are preprocessed into it first.

Usage:
    uv run python -m entrypoints.training --config configs/train.yml
    uv run python -m entrypoints.training --config configs/train.yml \
        --epochs 30 --model.lora_rank 8
"""

import logging
from dataclasses import asdict

from config.common import parse_config
from config.preprocessing import PreprocessingConfig
from config.training import TrainConfig
from entrypoints.common import setup_run
from entrypoints.preprocessing import preprocess
from training.train import run_training, save_run_config

logger: logging.Logger = logging.getLogger(__name__)


def preprocessing_config(config: TrainConfig) -> PreprocessingConfig | None:
    """Returns the preprocessing that fills data.geometry_dir before training.

    Args:
        config: settings of the run.

    Returns:
        The preprocessing config, or None when the run has no preprocessing.
    """
    if config.preprocessing is None:
        return None
    return PreprocessingConfig(
        **asdict(config.preprocessing), output_dir=config.data.geometry_dir
    )


if __name__ == "__main__":
    config: TrainConfig = parse_config(TrainConfig)
    preprocessing: PreprocessingConfig | None = preprocessing_config(config)
    if preprocessing is not None and (failed := preprocess(preprocessing)):
        logger.warning("%d gallery parts could not be preprocessed", failed)
    save_run_config(config)
    run_training(config, setup_run())
