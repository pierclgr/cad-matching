"""Tests a checkpoint on a labels CSV, with the validation metrics.

Each drawing of the CSV is ranked against every copy and candidate pose of the
parts listed in the same CSV, as in validation. The metrics (loss, top-1,
MRR@10) are logged, and written as a TensorBoard run next to the checkpoint:
`<checkpoint folder>/test/<checkpoint name>_<CSV name>`, at the step of the
checkpoint epoch.

Usage:
    uv run python -m entrypoints.testing --config configs/test.yml
    uv run python -m entrypoints.testing --config configs/test.yml \
        --checkpoint data/runs/first/epoch_010.pt
"""

import logging
from dataclasses import asdict
from pathlib import Path

import torch
from torch.utils.tensorboard import SummaryWriter

from config.common import parse_config
from config.evaluation import EvaluationConfig
from entrypoints.common import setup_run
from training.checkpointing import load_checkpoint
from training.dataset import PairDataset, read_labels
from training.validation import ValidationMetrics, validate

TEST_RUNS_DIR: str = "test"  # TensorBoard runs of the tests, by checkpoint
TAG_PREFIX: str = "test/"  # of the TensorBoard tags of the test metrics

logger: logging.Logger = logging.getLogger(__name__)


def test(config: EvaluationConfig) -> None:
    """Tests the checkpoint, logs the metrics and writes them to TensorBoard.

    Args:
        config: checkpoint, labelled drawings and batching.
    """
    device: torch.device = setup_run()
    image_encoder, cad_encoder, loss_fn, model, checkpoint = load_checkpoint(
        config.checkpoint, device
    )
    # first copy and pose 0 for the loss, as in validation
    dataset: PairDataset = PairDataset(
        read_labels(config.data.labels),
        config.data.drawings_dir,
        config.data.geometry_dir,
        model.image_size,
        deterministic=True,
    )
    logger.info(
        "testing %s (epoch %d) on %d drawings, on %s",
        config.checkpoint, checkpoint["epoch"], len(dataset), device,
    )
    metrics: ValidationMetrics = validate(
        dataset, image_encoder, cad_encoder, loss_fn, config.loader
    )
    logger.info(
        "test loss %.4f  top1 %.4f  mrr10 %.4f",
        metrics.loss, metrics.top1, metrics.mrr10,
    )
    # one TensorBoard run per checkpoint and CSV, next to the training run
    run_dir: Path = (
        config.checkpoint.parent
        / TEST_RUNS_DIR
        / f"{config.checkpoint.stem}_{config.data.labels.stem}"
    )
    epoch: int = checkpoint["epoch"]
    with SummaryWriter(run_dir) as writer:
        for name, value in asdict(metrics).items():
            writer.add_scalar(f"{TAG_PREFIX}{name}", value, epoch)
    logger.info("TensorBoard run: %s", run_dir)


if __name__ == "__main__":
    test(parse_config(EvaluationConfig))
