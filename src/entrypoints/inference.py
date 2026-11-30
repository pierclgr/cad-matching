"""Predicts the gallery parts of one drawing PNG or a folder of drawing PNGs.

Writes a CSV with columns drawing_id, ranked: up to ten space-separated part
ids, best first. When the best part scores below the calibrated cutoff,
NO_MATCH comes first, followed by the best parts.

The NO_MATCH threshold is read from the checkpoint, which must be calibrated.

Usage:
    uv run python -m entrypoints.inference --config configs/infer.yml
    uv run python -m entrypoints.inference --config configs/infer.yml \
        --input challenge/drawings/heldout/<drawing_id>.png
"""

import csv
import logging
from pathlib import Path

import torch

from calibration.calibrate import CALIBRATION_KEY, NO_MATCH, NoMatchThreshold
from config.common import parse_config
from config.inference import InferenceConfig
from entrypoints.common import setup_run
from model.retrieval import embed_drawings, embed_poses, score_parts
from training.checkpointing import load_checkpoint

PARTIAL_SUFFIX: str = ".partial"  # stem suffix of an unfinished .npz

logger: logging.Logger = logging.getLogger(__name__)


def infer(config: InferenceConfig) -> None:
    """Predicts the drawings and writes the CSV.

    Args:
        config: drawings, gallery, checkpoint, output CSV and batching.

    Raises:
        ValueError: if the input holds no PNG, the checkpoint has no
            calibration or the gallery has no preprocessed part.
    """
    drawings: list[Path] = (
        [config.input] if config.input.is_file()
        else sorted(config.input.glob("*.png"))
    )
    if not drawings:
        raise ValueError(f"no drawing PNG found: {config.input}")
    device: torch.device = setup_run()
    image_encoder, cad_encoder, _, model, contents = load_checkpoint(
        config.checkpoint, device
    )
    if CALIBRATION_KEY not in contents:
        raise ValueError(
            f"checkpoint has no NO_MATCH threshold: {config.checkpoint} "
            "(run calibration on it first)"
        )
    threshold: NoMatchThreshold = NoMatchThreshold(
        contents[CALIBRATION_KEY]["threshold"]
    )
    logger.info("NO_MATCH cutoff %.6f", threshold.value)

    part_ids: list[str] = sorted(
        path.stem
        for path in config.geometry_dir.glob("*.npz")
        if not path.stem.endswith(PARTIAL_SUFFIX)
    )
    if not part_ids:
        raise ValueError(f"no preprocessed part in {config.geometry_dir}")
    poses, pose_parts = embed_poses(
        cad_encoder, part_ids, config.geometry_dir, config.loader
    )
    logger.info(
        "indexed %d gallery parts (%d poses)", len(part_ids), len(poses)
    )
    embeddings: torch.Tensor = embed_drawings(
        image_encoder, drawings, model.image_size, config.loader
    )
    predictions: list[list[str]] = threshold.rank(
        score_parts(embeddings, poses, pose_parts, len(part_ids)), part_ids
    )

    config.output.parent.mkdir(parents=True, exist_ok=True)
    with config.output.open("w", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(("drawing_id", "ranked"))
        writer.writerows(
            (path.stem, " ".join(ranked))
            for path, ranked in zip(drawings, predictions)
        )
    num_no_match: int = sum(ranked[0] == NO_MATCH for ranked in predictions)
    logger.info(
        "wrote %d predictions to %s (%d NO_MATCH first)",
        len(predictions), config.output, num_no_match,
    )


if __name__ == "__main__":
    infer(parse_config(InferenceConfig))
