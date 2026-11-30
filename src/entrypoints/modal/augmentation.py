"""Adds unlabelled gallery parts to a labels CSV on the `cad-data` volume.

Runs `entrypoints.augmentation` in a CPU container on the volume files and
saves the output CSV to the volume. The job is detached; its logs show the
number of added parts.

Usage:
    uv run python -m entrypoints.modal.augmentation \
        --config configs/modal/augment.yml
"""

import modal

from config.augmentation import AugmentationConfig
from config.common import parse_config
from entrypoints.augmentation import augment
from entrypoints.modal.common import VOLUME_ROOT, image, launch, volume

app: modal.App = modal.App("cad-augmentation")


@app.function(image=image, volumes={VOLUME_ROOT: volume})
def run_augmentation_job(config: AugmentationConfig) -> None:
    """Writes the augmented labels CSV to the volume.

    Args:
        config: labels, test labels, gallery and output CSV, with volume
            paths.
    """
    augment(config)
    volume.commit()


if __name__ == "__main__":
    launch(app, run_augmentation_job, parse_config(AugmentationConfig))
