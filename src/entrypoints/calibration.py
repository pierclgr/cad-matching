"""Fits the NO_MATCH threshold of a checkpoint and adds it to the checkpoint.

Each drawing of the CSV is scored against the parts listed in the same CSV.
The given checkpoint file is updated with a "calibration" section.

Usage:
    uv run python -m entrypoints.calibration --config configs/calibrate.yml
"""

import logging

import torch

from calibration.calibrate import (
    add_calibration,
    calibrate_checkpoint,
    format_result,
    read_calibration_labels,
)
from config.common import parse_config
from config.evaluation import EvaluationConfig
from entrypoints.common import setup_run

logger: logging.Logger = logging.getLogger(__name__)


def calibrate(config: EvaluationConfig) -> None:
    """Fits the threshold and writes it into the checkpoint.

    Args:
        config: checkpoint, labelled drawings and batching.
    """
    device: torch.device = setup_run()
    result: dict = calibrate_checkpoint(
        config.checkpoint,
        read_calibration_labels(config.data.labels),
        config.data.drawings_dir,
        config.data.geometry_dir,
        config.loader,
        device,
    )
    result["labels"] = str(config.data.labels)
    add_calibration(config.checkpoint, result)
    logger.info("updated %s: %s", config.checkpoint, format_result(result))


if __name__ == "__main__":
    calibrate(parse_config(EvaluationConfig))
