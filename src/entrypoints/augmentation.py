"""Adds unlabelled gallery parts to a labels CSV, as rows with no drawing.

Unlabelled parts are the gallery STEP files whose part is in neither the
labels CSV nor the test labels CSV. A random `fraction` of them is added, one
row per part with an empty drawing_id. The rows of the labels CSV are kept as
they are. The result is written to `output`, which may be the labels CSV
itself. Run it once, before training.

Usage:
    uv run python -m entrypoints.augmentation --config configs/augment.yml
    uv run python -m entrypoints.augmentation --config configs/augment.yml \
        --fraction 0.2 --output challenge/labels/train.csv
"""

import csv
import logging
import random

from config.augmentation import AugmentationConfig
from config.common import parse_config
from entrypoints.common import LOG_FORMAT
from training.dataset import read_labels

NO_DRAWING: str = ""  # drawing_id of an added part
STEP_PATTERN: str = "*.step"  # gallery files, one per part

logger: logging.Logger = logging.getLogger(__name__)


def augment(config: AugmentationConfig) -> None:
    """Samples unlabelled parts and writes the augmented labels CSV.

    Args:
        config: labels, test labels, gallery, output CSV, fraction and seed.

    Raises:
        ValueError: if the gallery folder has no STEP file.
    """
    logging.basicConfig(level=logging.INFO, format=LOG_FORMAT)
    with config.labels.open(newline="") as labels_file:
        reader: csv.DictReader = csv.DictReader(labels_file)
        rows: list[dict[str, str]] = list(reader)
        columns: list[str] = list(reader.fieldnames or [])

    # parts of the labels (added rows too) and of the test labels
    labelled: set[str] = {
        part for row in rows for part in row["part_ids"].split()
    }
    for parts in read_labels(config.test_labels).values():
        labelled.update(parts)

    gallery: list[str] = sorted(
        path.stem for path in config.gallery_dir.glob(STEP_PATTERN)
    )
    if not gallery:
        raise ValueError(f"no STEP file in {config.gallery_dir}")
    unlabelled: list[str] = [part for part in gallery if part not in labelled]
    count: int = round(config.fraction * len(unlabelled))
    sample: list[str] = sorted(
        random.Random(config.seed).sample(unlabelled, count)
    )

    config.output.parent.mkdir(parents=True, exist_ok=True)
    with config.output.open("w", newline="") as output_file:
        writer: csv.DictWriter = csv.DictWriter(output_file, columns)
        writer.writeheader()
        writer.writerows(rows)
        writer.writerows(
            {"drawing_id": NO_DRAWING, "part_ids": part} for part in sample
        )
    logger.info(
        "added %d of %d unlabelled parts (%d in the gallery) to %d rows: %s",
        count,
        len(unlabelled),
        len(gallery),
        len(rows),
        config.output,
    )


if __name__ == "__main__":
    augment(parse_config(AugmentationConfig))
