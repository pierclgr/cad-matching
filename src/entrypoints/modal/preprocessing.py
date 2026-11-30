"""Preprocesses STEP files on the `cad-data` volume, in parallel containers.

A coordinator job lists the STEP files that have no .npz yet and sends them
in batches to parallel containers. The job is detached: it keeps running when
this command ends. Paths are absolute
container paths (/data/...) or relative to the volume root.

Usage:
    uv run python -m entrypoints.modal.preprocessing \
        --config configs/modal/preprocess.yml
"""

from pathlib import Path

import modal

from config.common import parse_config
from config.preprocessing import PreprocessingConfig
from entrypoints.modal.common import (
    TIMEOUT_SECONDS,
    VOLUME_ROOT,
    image,
    launch,
    volume,
    volume_path,
)
from preprocessing.preprocess_geometry import GeometryPreprocessor

BATCH_SIZE: int = 50  # STEP files processed by one container call
MAX_CONTAINERS: int = 100  # containers running at the same time
BATCH_TIMEOUT_SECONDS: int = 3600  # max duration of one container call

app: modal.App = modal.App("cad-preprocessing")


@app.function(
    image=image,
    volumes={VOLUME_ROOT: volume},
    cpu=1.0,
    timeout=BATCH_TIMEOUT_SECONDS,
    max_containers=MAX_CONTAINERS,
)
def process_batch(paths: list[str], output_dir: str) -> list[dict[str, str]]:
    """Processes a batch of STEP files and saves their .npz on the volume.

    Args:
        paths: absolute paths of the STEP files.
        output_dir: absolute path of the .npz folder.

    Returns:
        The results of the parts of the batch.
    """
    pipeline: GeometryPreprocessor = GeometryPreprocessor(Path(output_dir))
    rows: list[dict[str, str]] = [
        pipeline.process_part(Path(path)) for path in paths
    ]
    volume.commit()
    return rows


@app.function(
    image=image, volumes={VOLUME_ROOT: volume}, timeout=TIMEOUT_SECONDS
)
def run_preprocessing_job(config: PreprocessingConfig) -> int:
    """Preprocesses the STEP files that have no .npz yet.

    Args:
        config: STEP files and output folder, with volume paths.

    Returns:
        The number of files that failed.
    """
    source: Path = VOLUME_ROOT / volume_path(config.input)
    output_dir: Path = VOLUME_ROOT / volume_path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    volume.commit()  # the batch containers must see the output folder
    pipeline: GeometryPreprocessor = GeometryPreprocessor(output_dir)
    todo, done_before = pipeline.list_todo(source, config.limit)
    print(f"{len(todo)} to do, {done_before} already done", flush=True)
    if not todo:
        return 0

    batches: list[list[str]] = [
        [str(path) for path in todo[start:start + BATCH_SIZE]]
        for start in range(0, len(todo), BATCH_SIZE)
    ]
    done: int = 0
    failed: int = 0
    for rows in process_batch.map(
        batches, kwargs={"output_dir": str(output_dir)}
    ):
        failed_rows: list[str] = [
            pipeline.format_row(row) for row in rows if row["status"] != "ok"
        ]
        done += len(rows)
        failed += len(failed_rows)
        print(
            f"[{done}/{len(todo)}] done", *failed_rows, sep="\n  ", flush=True
        )
    print(f"finished: {done - failed} ok, {failed} failed", flush=True)
    return failed


if __name__ == "__main__":
    launch(app, run_preprocessing_job, parse_config(PreprocessingConfig))
