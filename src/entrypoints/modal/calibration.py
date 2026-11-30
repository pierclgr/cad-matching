"""Fits the NO_MATCH threshold of a checkpoint on a Modal GPU.

The threshold is added to the checkpoint file on the volume. The job is
detached; read the result in its logs (`modal app logs <app ID>`, printed
at launch).

Usage:
    uv run python -m entrypoints.modal.calibration \
        --config configs/modal/calibrate.yml
"""

from dataclasses import replace

import modal

from config.common import parse_config
from config.evaluation import EvaluationConfig
from entrypoints.calibration import calibrate
from entrypoints.modal.common import (
    GPU_FUNCTION,
    copy_data_to_local,
    launch,
    volume,
)

app: modal.App = modal.App("cad-calibration")


@app.function(**GPU_FUNCTION)
def run_calibration_job(config: EvaluationConfig) -> None:
    """Copies the data to local disk, calibrates and saves the checkpoint.

    Args:
        config: checkpoint, data and batching, with volume paths.
    """
    calibrate(replace(config, data=copy_data_to_local(config.data)))
    volume.commit()


if __name__ == "__main__":
    launch(app, run_calibration_job, parse_config(EvaluationConfig))
