"""Config of the geometry preprocessing of STEP files."""

from dataclasses import dataclass
from pathlib import Path


@dataclass
class GalleryPreprocessingConfig:
    """STEP files to preprocess; the output folder is set by the caller.

    In a training config, the output folder is `data.geometry_dir`.
    """

    input: Path  # one STEP file or a folder of STEP files
    workers: int | None = None  # local processes (None: all CPU cores)
    limit: int | None = None  # only the first N STEP files of a folder


@dataclass(kw_only=True)
class PreprocessingConfig(GalleryPreprocessingConfig):
    """STEP files to preprocess and the output folder."""

    output_dir: Path  # one .npz per STEP file
