"""Builds and runs training for the drawing and CAD encoders."""

import json
import logging
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path

import torch
import yaml
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader
from transformers import set_seed

from calibration.calibrate import (
    add_calibration,
    calibrate_checkpoint,
    format_result,
)
from config.common import DataConfig
from config.training import TrainConfig
from model.build import build_encoders
from training.dataset import PairDataset, read_labels, read_negative_parts
from training.loss import SymmetricInfoNCELoss
from training.optimization import build_optimizer, build_scheduler
from training.split import split_by_group
from training.trainer import BEST_CHECKPOINT, EPOCH_CHECKPOINT, fit

RUN_CONFIG_FILE: str = "config.yml"  # final run config, saved for the record

logger: logging.Logger = logging.getLogger(__name__)


def save_run_config(config: TrainConfig) -> None:
    """Saves the run config as config.yml in the output directory.

    Call it with the config as the user gave it, so the record keeps the
    original paths (a Modal job trains on local copies of the data).

    Args:
        config: settings of the run.
    """
    config.output_dir.mkdir(parents=True, exist_ok=True)
    # JSON round trip turns the Path fields into plain strings for YAML
    plain_config: dict = json.loads(json.dumps(asdict(config), default=str))
    (config.output_dir / RUN_CONFIG_FILE).write_text(
        yaml.safe_dump(plain_config, sort_keys=False)
    )


def run_training(
    config: TrainConfig,
    device: torch.device,
    on_epoch_end: Callable[[int], None] = lambda epoch: None,
) -> None:
    """Builds data, model and optimizer from a config, then trains.

    All the randomness comes from `config.seed`, so a run can be repeated
    (up to small differences of the GPU kernels). With a calibration section,
    the NO_MATCH threshold is then fitted on the validation drawings and
    written into the chosen checkpoint.

    Args:
        config: settings of the run.
        device: device the encoders run on.
        on_epoch_end: called with the epoch number after its checkpoints.
    """
    logger.info("training on %s with %s", device, config)
    set_seed(config.seed)  # random, numpy and torch (CPU and GPU)
    data: DataConfig = config.data
    labels: dict[str, list[str]] = read_labels(data.labels)
    if config.limit is not None:
        labels = dict(list(labels.items())[: config.limit])
    train_labels, validation_labels = split_by_group(
        labels, config.split.validation_fraction, config.seed
    )
    # parts with no drawing (labels CSV rows with an empty drawing_id): only
    # negatives, in the training set
    negative_parts: list[str] = read_negative_parts(data.labels)
    logger.info(
        "%d train drawings, %d validation drawings, %d negative parts",
        len(train_labels),
        len(validation_labels),
        len(negative_parts),
    )
    train_set: PairDataset = PairDataset(
        train_labels,
        data.drawings_dir,
        data.geometry_dir,
        config.model.image_size,
        negative_parts=negative_parts,
    )
    validation_set: PairDataset = PairDataset(
        validation_labels,
        data.drawings_dir,
        data.geometry_dir,
        config.model.image_size,
        deterministic=True,
    )
    # the last incomplete batch is dropped: the loss always sees full batches
    train_loader: DataLoader = DataLoader(
        train_set,
        batch_size=config.loader.batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=config.loader.num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=config.loader.num_workers > 0,
    )

    image_encoder, cad_encoder = build_encoders(config.model, device)
    loss: SymmetricInfoNCELoss = SymmetricInfoNCELoss(config.loss).to(device)
    optimizer: torch.optim.AdamW = build_optimizer(
        image_encoder, cad_encoder, loss, config.optimizer
    )
    scheduler: LambdaLR = build_scheduler(
        optimizer,
        config.epochs * len(train_loader),
        config.optimizer.warmup_fraction,
    )
    last_epoch: int = fit(
        train_loader,
        validation_set,
        image_encoder,
        cad_encoder,
        loss,
        optimizer,
        scheduler,
        config,
        on_epoch_end,
    )
    if config.calibration is None:
        return
    checkpoint: Path = config.output_dir / (
        BEST_CHECKPOINT
        if config.calibration.checkpoint == "best"
        else EPOCH_CHECKPOINT.format(epoch=last_epoch)
    )
    result: dict = calibrate_checkpoint(
        checkpoint,
        validation_labels,
        data.drawings_dir,
        data.geometry_dir,
        config.loader,
        device,
    )
    # file name only: a Modal job reads a local copy (full path in config.yml)
    result["labels"] = f"validation split of {data.labels.name}"
    add_calibration(checkpoint, result)
    logger.info("calibrated %s: %s", checkpoint, format_result(result))
