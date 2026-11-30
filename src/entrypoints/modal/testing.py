"""Tests a checkpoint on a Modal GPU, from a config with volume paths.

The metrics go to the job logs (`modal app logs <app ID>`, printed at
launch) and to a TensorBoard run next to the checkpoint on the volume. The
job is detached.

Usage:
    uv run python -m entrypoints.modal.testing --config configs/modal/test.yml
"""

from dataclasses import replace

import modal

from config.common import parse_config
from config.evaluation import TestConfig
from entrypoints.modal.common import (
    GPU_FUNCTION,
    copy_data_to_local,
    launch,
    volume,
)
from entrypoints.testing import test

app: modal.App = modal.App("cad-testing")


@app.function(**GPU_FUNCTION)
def run_test_job(config: TestConfig) -> None:
    """Copies the data to local disk, tests, saves the TensorBoard run.

    Args:
        config: checkpoint, data, candidates and batching, with volume
            paths.
    """
    test(replace(config, data=copy_data_to_local(config.data)))
    volume.commit()


if __name__ == "__main__":
    launch(app, run_test_job, parse_config(TestConfig))
