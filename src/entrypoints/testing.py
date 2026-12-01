"""Tests a checkpoint on a labels CSV, with the validation metrics.

Each drawing of the CSV is ranked against every copy and candidate pose of the
parts listed in the same CSV, as in validation, or against the whole gallery
with `full_gallery: true`. The metrics (loss, top-1, MRR@10) are logged, and
written as a TensorBoard run next to the checkpoint:
`<checkpoint folder>/test/<checkpoint name>_<CSV name>[_full_gallery]`, at
the step of the checkpoint epoch.

With `no_match_fraction`, a random share of the drawings also lose their part
from their own candidates (no file is deleted), so NO_MATCH is their right
answer. The predictions are then ranked as at inference, with the NO_MATCH
cutoff of the checkpoint, and top-1 and MRR@10 count a correct NO_MATCH as
right (tags `top1_no_match` and `mrr10_no_match`).

Usage:
    uv run python -m entrypoints.testing --config configs/test.yml
    uv run python -m entrypoints.testing --config configs/test.yml \
        --checkpoint data/runs/first/epoch_010.pt
"""

import logging
from pathlib import Path

import torch
from torch.utils.tensorboard import SummaryWriter

from config.common import parse_config
from config.testing import TestConfig
from entrypoints.common import setup_run
from model.retrieval import gallery_part_ids
from training.checkpointing import load_checkpoint
from training.dataset import PairDataset, read_labels
from training.validation import (
    DatasetScores,
    no_match_metrics,
    retrieval_metrics,
    score_dataset,
)

TEST_RUNS_DIR: str = "test"  # TensorBoard runs of the tests, by checkpoint
TAG_PREFIX: str = "test/"  # of the TensorBoard tags of the test metrics
FULL_GALLERY_SUFFIX: str = "_full_gallery"  # of the run of a full-gallery test
NO_MATCH_SUFFIX: str = "_no_match"  # of the NO_MATCH metric names

logger: logging.Logger = logging.getLogger(__name__)


def test(config: TestConfig) -> None:
    """Tests the checkpoint, logs the metrics and writes them to TensorBoard.

    Args:
        config: checkpoint, labelled drawings, candidates and batching.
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
    candidates: list[str] | None = (
        gallery_part_ids(config.data.geometry_dir)
        if config.full_gallery
        else None
    )
    logger.info(
        "testing %s (epoch %d) on %d drawings against %s, on %s",
        config.checkpoint, checkpoint["epoch"], len(dataset),
        "the CSV parts" if candidates is None
        else f"the whole gallery ({len(candidates)} parts)",
        device,
    )
    scored: DatasetScores = score_dataset(
        dataset, image_encoder, cad_encoder, loss_fn, config.loader, candidates
    )
    top1, mrr10 = retrieval_metrics(
        scored.scores, scored.drawing_groups, scored.part_groups
    )
    metrics: dict[str, float] = {
        "loss": scored.loss, "top1": top1, "mrr10": mrr10
    }
    if config.no_match_fraction is not None:
        threshold = loss_fn.threshold.item()
        logger.info(
            "NO_MATCH cutoff %.6f, part hidden for %.0f%% of the drawings",
            threshold, 100 * config.no_match_fraction,
        )
        (
            metrics[f"top1{NO_MATCH_SUFFIX}"],
            metrics[f"mrr10{NO_MATCH_SUFFIX}"],
        ) = no_match_metrics(
            threshold,
            scored.scores,
            scored.part_ids,
            scored.drawing_groups,
            scored.part_groups,
            config.no_match_fraction,
            config.seed,
        )
    logger.info(
        "test %s",
        "  ".join(f"{name} {value:.4f}" for name, value in metrics.items()),
    )
    # one TensorBoard run per checkpoint and CSV, next to the training run
    run_dir: Path = (
        config.checkpoint.parent
        / TEST_RUNS_DIR
        / f"{config.checkpoint.stem}_{config.data.labels.stem}"
        f"{FULL_GALLERY_SUFFIX if config.full_gallery else ''}"
    )
    epoch: int = checkpoint["epoch"]
    with SummaryWriter(run_dir) as writer:
        for name, value in metrics.items():
            writer.add_scalar(f"{TAG_PREFIX}{name}", value, epoch)
    logger.info("TensorBoard run: %s", run_dir)


if __name__ == "__main__":
    test(parse_config(TestConfig))
