"""Predicts the gallery parts of drawings on a Modal GPU.

The predictions CSV is written to `output` on the volume; download it with
`modal volume get cad-data <path without /data>`. The job is detached.

Usage:
    uv run python -m entrypoints.modal.inference \
        --config configs/modal/infer.yml
"""

from dataclasses import replace

import modal

from config.common import parse_config
from config.inference import InferenceConfig
from entrypoints.inference import infer
from entrypoints.modal.common import (
    GPU_FUNCTION,
    copy_to_local,
    launch,
    volume,
)

app: modal.App = modal.App("cad-inference")


@app.function(**GPU_FUNCTION)
def run_inference_job(config: InferenceConfig) -> None:
    """Copies drawings and gallery to local disk, predicts, saves the CSV.

    Args:
        config: drawings, gallery, checkpoint and output, with volume paths.
    """
    infer(
        replace(
            config,
            input=copy_to_local(config.input),
            geometry_dir=copy_to_local(config.geometry_dir),
        )
    )
    volume.commit()


if __name__ == "__main__":
    launch(app, run_inference_job, parse_config(InferenceConfig))
