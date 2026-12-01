"""Training epochs and the full training run with validation.

One step: batch -> both encoders -> loss (InfoNCE + NO_MATCH threshold) ->
backward -> gradient clipping -> optimizer step -> scheduler step. The drawing
encoder skips the negative parts, which have no drawing. Training runs in
float32, or with the encoders in bfloat16 autocast when `bf16` is set.
"""

import logging
import shutil
import time
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch.optim.lr_scheduler import LRScheduler
from torch.utils.tensorboard import SummaryWriter

from config.training import TrainConfig
from model.encoders.cad import CADEncoder
from model.encoders.image import DinoEncoder
from model.retrieval import gallery_part_ids
from training.checkpointing import MetricTracker, save_checkpoint
from training.dataset import PairDataset
from training.loss import SymmetricInfoNCELoss
from training.validation import METRIC_PREFIX, ValidationMetrics, validate

BEST_CHECKPOINT: str = "best.pt"  # copy of the best epoch checkpoint
EPOCH_CHECKPOINT: str = "epoch_{epoch:03d}.pt"  # checkpoint of one epoch
BYTES_PER_GB: float = 1024.0**3

logger: logging.Logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class StepMetrics:
    """Values measured at one training step."""

    loss: float  # loss of the batch (InfoNCE + threshold term)
    temperature: float  # loss temperature after the step
    threshold: float  # trained cosine cutoff
    learning_rate: float  # encoder learning rate used by the step
    seconds: float  # duration of the whole step
    cad_seconds: float  # duration of the CAD encoder forward (with its BFS)


def _synchronize(device: torch.device) -> None:
    """Waits for the GPU work queued so far, so timings are exact."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def train_epoch(
    batches: Iterable[dict],
    image_encoder: DinoEncoder,
    cad_encoder: CADEncoder,
    loss_fn: SymmetricInfoNCELoss,
    optimizer: torch.optim.Optimizer,
    scheduler: LRScheduler,
    max_grad_norm: float,
    writer: SummaryWriter,
    first_step: int,
    bf16: bool,
) -> tuple[float, int]:
    """Runs one training epoch and logs the metrics of every step.

    Args:
        batches: batches of `PairDataset` items (pixels, geometry, group_id,
            has_drawing).
        image_encoder: drawing encoder.
        cad_encoder: CAD encoder.
        loss_fn: loss with the learnable temperature and NO_MATCH threshold.
        optimizer: optimizer of the trainable weights.
        scheduler: learning-rate schedule, stepped once per batch.
        max_grad_norm: max global norm of the gradients.
        writer: TensorBoard writer of the step metrics.
        first_step: global step number of the epoch's first step.
        bf16: run the encoders in bfloat16 autocast.

    Returns:
        Mean loss over the epoch, and the number of steps it ran.
    """
    image_encoder.train()
    cad_encoder.train()
    device: torch.device = image_encoder.device
    params: list[torch.Tensor] = [
        param for group in optimizer.param_groups for param in group["params"]
    ]
    losses: list[float] = []
    for batch in batches:
        learning_rate: float = optimizer.param_groups[0]["lr"]
        start: float = time.perf_counter()
        has_drawing: torch.Tensor = batch["has_drawing"]
        if not has_drawing.any():
            continue
        with torch.autocast(device.type, torch.bfloat16, enabled=bf16):
            drawings: torch.Tensor = image_encoder(
                batch["pixels"][has_drawing]
            )
            _synchronize(device)
            cad_start: float = time.perf_counter()
            parts: torch.Tensor = cad_encoder(batch["geometry"])
            _synchronize(device)
        cad_seconds: float = time.perf_counter() - cad_start
        # loss in float32 (a no-op without bf16)
        loss: torch.Tensor = loss_fn(
            drawings.float(), parts.float(), batch["group_id"], has_drawing
        )

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, max_grad_norm)
        optimizer.step()
        scheduler.step()
        metrics: StepMetrics = StepMetrics(
            loss=loss.item(),  # waits for the GPU to finish the step
            temperature=loss_fn.temperature.item(),
            threshold=loss_fn.threshold.item(),
            learning_rate=learning_rate,
            seconds=time.perf_counter() - start,
            cad_seconds=cad_seconds,
        )
        losses.append(metrics.loss)
        step = len(losses)
        for name, value in asdict(metrics).items():
            writer.add_scalar(f"train/{name}", value, first_step + step)
        logger.info(
            "step %d  loss %.4f  temperature %.4f  lr %.2e  %.2fs (cad %.2fs)",
            step,
            metrics.loss,
            metrics.temperature,
            metrics.learning_rate,
            metrics.seconds,
            metrics.cad_seconds,
        )
    return sum(losses) / max(1, len(losses)), len(losses)


def fit(
    train_loader: Iterable[dict],
    validation_set: PairDataset,
    image_encoder: DinoEncoder,
    cad_encoder: CADEncoder,
    loss_fn: SymmetricInfoNCELoss,
    optimizer: torch.optim.Optimizer,
    scheduler: LRScheduler,
    config: TrainConfig,
    on_epoch_end: Callable[[int], None],
) -> None:
    """Trains and validates for up to `config.epochs` epochs.

    Step and epoch metrics are written for TensorBoard in the output
    directory. Every epoch is saved as epoch_XXX.pt. When enabled, best.pt is
    a copy of the epoch with the best `best_metric`, and training stops early
    after `patience` epochs without improvement of `early_stopping_metric`.
    With `full_gallery`, validation ranks every gallery part.

    Args:
        train_loader: training batches.
        validation_set: validation pairs, built with `deterministic=True`.
        image_encoder: drawing encoder.
        cad_encoder: CAD encoder.
        loss_fn: loss with the learnable temperature and NO_MATCH threshold.
        optimizer: optimizer of the trainable weights.
        scheduler: learning-rate schedule, stepped once per batch.
        config: settings of the run (epochs, output directory, gradient
            clipping, best and early stopping, validation candidates and
            batches, model).
        on_epoch_end: called with the epoch number after its checkpoints are
            written (e.g. to commit a Modal volume).

    """
    config.output_dir.mkdir(parents=True, exist_ok=True)
    candidates: list[str] | None = (
        gallery_part_ids(config.data.geometry_dir)
        if config.full_gallery
        else None
    )
    if candidates is not None:
        logger.info("validation against the whole gallery (%d parts)",
                    len(candidates))
    best: MetricTracker | None = (
        MetricTracker(config.best_metric) if config.best_metric else None
    )
    stopping: MetricTracker | None = (
        MetricTracker(config.early_stopping_metric)
        if config.early_stopping_metric
        else None
    )
    writer: SummaryWriter = SummaryWriter(config.output_dir)
    global_step: int = 0
    for epoch in range(1, config.epochs + 1):
        train_loss, steps = train_epoch(
            train_loader,
            image_encoder,
            cad_encoder,
            loss_fn,
            optimizer,
            scheduler,
            config.optimizer.gradient_clip_norm,
            writer,
            global_step,
            config.bf16,
        )
        global_step += steps
        validation_start: float = time.perf_counter()
        metrics: ValidationMetrics = validate(
            validation_set,
            image_encoder,
            cad_encoder,
            loss_fn,
            config.loader,
            config.no_match_fraction,
            config.seed,
            candidates,
        )
        validation_seconds: float = time.perf_counter() - validation_start
        writer.add_scalar("train/epoch_loss", train_loss, epoch)
        writer.add_scalar("time/validation_seconds", validation_seconds, epoch)
        if torch.cuda.is_available():
            peak_gb: float = torch.cuda.max_memory_allocated() / BYTES_PER_GB
            writer.add_scalar("system/peak_gpu_memory_gb", peak_gb, epoch)
        for name, value in asdict(metrics).items():
            writer.add_scalar(f"{METRIC_PREFIX}{name}", value, epoch)
        writer.flush()
        logger.info(
            "epoch %d  train loss %.4f  val loss %.4f  top1 %.4f  mrr10 %.4f"
            "  top1_no_match %.4f  mrr10_no_match %.4f  validation %.0fs",
            epoch,
            train_loss,
            metrics.loss,
            metrics.top1,
            metrics.mrr10,
            metrics.top1_no_match,
            metrics.mrr10_no_match,
            validation_seconds,
        )

        epoch_path: Path = config.output_dir / EPOCH_CHECKPOINT.format(
            epoch=epoch
        )
        save_checkpoint(
            epoch_path,
            epoch,
            image_encoder,
            cad_encoder,
            loss_fn,
            optimizer,
            scheduler,
            metrics,
            config.model,
        )
        if best is not None and best.update(metrics):
            best_path: Path = config.output_dir / BEST_CHECKPOINT
            shutil.copyfile(epoch_path, best_path)
        on_epoch_end(epoch)
        if stopping is not None:
            stopping.update(metrics)
            if stopping.epochs_since_best >= config.patience:
                logger.info("early stopping after epoch %d", epoch)
                break
    writer.close()
