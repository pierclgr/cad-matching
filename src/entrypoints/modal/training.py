"""Trains on a Modal GPU, from a config with volume paths.

Order of a run, all inside Modal:
1. preprocessing (with a preprocessing section): STEP files without an .npz
   in `data.geometry_dir` are processed in parallel containers
2. copy: the job copies labels, drawings and preprocessed gallery to its disk
3. training: checkpoints, config.yml and TensorBoard logs go to `output_dir`
   on the volume, which is committed after every epoch

The job is detached: it keeps running when this command ends.

Usage:
    uv run python -m entrypoints.modal.training \
        --config configs/modal/train.yml
    uv run python -m entrypoints.modal.training \
        --config configs/modal/train.yml \
        --output_dir /data/runs/smoke --epochs 1 --limit 128
"""

import os
from dataclasses import replace

import modal

from config.common import parse_config
from config.preprocessing import PreprocessingConfig
from config.training import TrainConfig
from entrypoints.common import setup_run
from entrypoints.modal.common import (
    GPU_FUNCTION,
    VOLUME_ROOT,
    cache,
    copy_data_to_local,
    launch,
    volume,
)
from entrypoints.modal.preprocessing import app as preprocess_app
from entrypoints.modal.preprocessing import run_preprocessing_job
from entrypoints.training import preprocessing_config
from training.train import run_training, save_run_config

app: modal.App = modal.App("cad-training")
app.include(preprocess_app)


@app.function(**GPU_FUNCTION)
def run_training_job(config: TrainConfig) -> None:
    """Preprocesses missing parts, copies the data to local disk, trains.

    Args:
        config: settings of the run, with volume paths.
    """
    preprocessing: PreprocessingConfig | None = preprocessing_config(config)
    if preprocessing is not None:
        failed: int = run_preprocessing_job.remote(preprocessing)
        if failed:
            print(f"warning: {failed} gallery parts could not be preprocessed")
        # reload to see the new .npz files; Modal refuses a reload while the
        # working folder is inside the volume
        os.chdir("/")
        volume.reload()
        os.chdir(VOLUME_ROOT)

    cache_committed: bool = False

    def commit(epoch: int) -> None:
        # checkpoints of the epoch; the model cache once, after the download
        nonlocal cache_committed
        volume.commit()
        if not cache_committed:
            cache.commit()
            cache_committed = True

    save_run_config(config)  # volume paths, before the swap to local copies
    run_training(
        replace(config, data=copy_data_to_local(config.data)),
        setup_run(),
        commit,
    )
    volume.commit()


if __name__ == "__main__":
    launch(app, run_training_job, parse_config(TrainConfig))
