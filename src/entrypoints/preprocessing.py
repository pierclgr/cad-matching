"""Preprocesses one STEP file or a folder of STEP files, from a config file.

Writes one .npz per STEP file in `output_dir`. Files that already have an
.npz are skipped, so a stopped run can be started again.

Usage:
    uv run python -m entrypoints.preprocessing \
        --config configs/preprocess.yml
    uv run python -m entrypoints.preprocessing \
        --config configs/preprocess.yml \
        --input challenge/gallery/<part_id>.step
"""

import logging

from config.common import parse_config
from config.preprocessing import PreprocessingConfig
from entrypoints.common import LOG_FORMAT
from preprocessing.preprocess_geometry import GeometryPreprocessor

logger: logging.Logger = logging.getLogger(__name__)


def preprocess(config: PreprocessingConfig) -> int:
    """Preprocesses the STEP files that have no .npz yet, in parallel.

    Args:
        config: STEP files, output folder, workers and limit.

    Returns:
        The number of files that failed.
    """
    logging.basicConfig(level=logging.INFO, format=LOG_FORMAT)
    pipeline: GeometryPreprocessor = GeometryPreprocessor(config.output_dir)
    todo, done_before = pipeline.list_todo(config.input, config.limit)
    logger.info("%d to do, %d already done", len(todo), done_before)
    failed: int = 0
    rows = pipeline.process_parts(todo, config.workers)
    for done, row in enumerate(rows, start=1):
        failed += row["status"] != "ok"
        logger.info("[%d/%d] %s", done, len(todo), pipeline.format_row(row))
    logger.info("finished: %d ok, %d failed", len(todo) - failed, failed)
    return failed


if __name__ == "__main__":
    preprocess(parse_config(PreprocessingConfig))
