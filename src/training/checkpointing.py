"""Checkpoints and the tracking of the best value of a validation metric.

A checkpoint holds what training changes: the trainable weights of both
encoders (LoRA adapters and heads), the loss temperature, the optimizer and
scheduler state, the epoch and its validation metrics. It also holds the model
and loss settings, so a checkpoint alone is enough to rebuild the encoders.
The frozen backbones are reloaded from their pretrained weights. Calibration
later adds a "calibration" section with the NO_MATCH threshold.
"""

from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn as nn
from torch.optim.lr_scheduler import LRScheduler

from config.common import ModelConfig
from config.training import LossConfig
from model.build import build_encoders
from model.encoders.cad import CADEncoder
from model.encoders.image import DinoEncoder
from training.loss import SymmetricInfoNCELoss
from training.validation import METRIC_PREFIX, ValidationMetrics

# validation metrics as named in the config, and whether higher is better
HIGHER_IS_BETTER: dict[str, bool] = {
    "val/loss": False, "val/top1": True, "val/mrr10": True
}


class MetricTracker:
    """Tracks the best value of one validation metric over the epochs."""

    def __init__(self, metric: str) -> None:
        """Sets the tracked metric.

        Args:
            metric: a key of HIGHER_IS_BETTER.

        Raises:
            ValueError: if the metric is unknown.
        """
        if metric not in HIGHER_IS_BETTER:
            choices: list[str] = sorted(HIGHER_IS_BETTER)
            raise ValueError(
                f"unknown metric: {metric} (choose from {choices})"
            )
        self.metric: str = metric
        self.best: float | None = None  # best value so far, higher is better
        self.epochs_since_best: int = 0  # epochs without improvement

    def update(self, metrics: ValidationMetrics) -> bool:
        """Records the metrics of an epoch.

        Returns:
            True when the tracked metric improved on the best value.
        """
        value: float = getattr(
            metrics, self.metric.removeprefix(METRIC_PREFIX)
        )
        if not HIGHER_IS_BETTER[self.metric]:
            value = -value  # compare as if higher is better
        improved: bool = self.best is None or value > self.best
        if improved:
            self.best = value
            self.epochs_since_best = 0
        else:
            self.epochs_since_best += 1
        return improved


def trainable_state(module: nn.Module) -> dict[str, torch.Tensor]:
    """Returns the trainable weights of a module, on the CPU."""
    return {
        name: param.detach().cpu()
        for name, param in module.named_parameters()
        if param.requires_grad
    }


def save_checkpoint(
    path: Path,
    epoch: int,
    image_encoder: nn.Module,
    cad_encoder: nn.Module,
    loss_fn: SymmetricInfoNCELoss,
    optimizer: torch.optim.Optimizer,
    scheduler: LRScheduler,
    metrics: ValidationMetrics,
    model: ModelConfig,
) -> None:
    """Saves the training state of an epoch.

    Args:
        path: file to write.
        epoch: epoch number (from 1).
        image_encoder: drawing encoder.
        cad_encoder: CAD encoder.
        loss_fn: contrastive loss holding the temperature and its settings.
        optimizer: optimizer of the trainable weights.
        scheduler: learning-rate schedule.
        metrics: validation metrics of the epoch.
        model: settings the encoders were built with.
    """
    torch.save(
        {
            "epoch": epoch,
            "image_encoder": trainable_state(image_encoder),
            "cad_encoder": trainable_state(cad_encoder),
            "log_temperature": loss_fn.log_temperature.detach().cpu(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "metrics": asdict(metrics),
            "model": asdict(model),
            "loss": asdict(loss_fn.config),
        },
        path,
    )


def restore_trainable_state(
    module: nn.Module, weights: dict[str, torch.Tensor]
) -> None:
    """Restores all and only the trainable weights of a module.

    Args:
        module: encoder built with the settings of the checkpoint run.
        weights: output of `trainable_state`, from a checkpoint.

    Raises:
        ValueError: if the weight names do not match the trainable weights.
    """
    expected: set[str] = set(trainable_state(module))
    if weights.keys() != expected:
        raise ValueError(
            "checkpoint trainable weights do not match the configured "
            "encoder: "
            f"{len(weights)} saved, {len(expected)} expected"
        )
    module.load_state_dict(weights, strict=False)


def load_checkpoint(
    path: Path, device: torch.device
) -> tuple[DinoEncoder, CADEncoder, SymmetricInfoNCELoss, ModelConfig, dict]:
    """Rebuilds both encoders and the loss from a checkpoint, in eval mode.

    Args:
        path: epoch_XXX.pt or best.pt written by `save_checkpoint`.
        device: device the encoders run on.

    Returns:
        Image encoder, CAD encoder, loss with its trained temperature, the
        model settings and the checkpoint contents.

    Raises:
        ValueError: if the checkpoint has no model or loss settings (it was
            saved by an older version of the code).
    """
    checkpoint: dict = torch.load(path, map_location="cpu", weights_only=True)
    missing: list[str] = [
        key for key in ("model", "loss") if key not in checkpoint
    ]
    if missing:
        raise ValueError(
            f"checkpoint has no {' and '.join(missing)} settings: {path}"
        )
    model: ModelConfig = ModelConfig(**checkpoint["model"])
    image_encoder, cad_encoder = build_encoders(model, device)
    restore_trainable_state(image_encoder, checkpoint["image_encoder"])
    restore_trainable_state(cad_encoder, checkpoint["cad_encoder"])
    loss_fn: SymmetricInfoNCELoss = SymmetricInfoNCELoss(
        LossConfig(**checkpoint["loss"])
    ).to(device)
    with torch.no_grad():
        loss_fn.log_temperature.copy_(checkpoint["log_temperature"])
    image_encoder.eval()
    cad_encoder.eval()
    return image_encoder, cad_encoder, loss_fn, model, checkpoint
