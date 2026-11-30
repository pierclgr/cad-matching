"""Modal resources shared by the GPU entrypoints, and the job launcher.

Configs of the Modal entrypoints hold container paths. The `cad-data` volume
is mounted at /data, which is also the working folder of the jobs: an absolute
path stays as it is (e.g. /data/runs/full_b64/best.pt), and a relative path is
relative to the volume root (e.g. runs/full_b64/best.pt). A job copies the
data it reads to the container disk first, because reading many small files
from the volume is slow.

Hugging Face downloads are cached on the `hf-cache` volume; the `huggingface`
secret gives the token for the gated DINOv3 weights.
"""

import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import modal

from config.common import DataConfig

VOLUME_NAME: str = "cad-data"  # drawings, labels, preprocessed gallery, runs
VOLUME_ROOT: Path = Path("/data")  # where the data volume is mounted
LOCAL_ROOT: Path = Path("/tmp/data")  # local copy of the data read by a job
COPY_THREADS: int = 64  # parallel file copies (many small files)
CACHE_VOLUME_NAME: str = "hf-cache"  # Hugging Face download cache
CACHE_ROOT: Path = Path("/hf_cache")  # where the cache volume is mounted
SECRET_NAME: str = "huggingface"  # Modal secret with the Hugging Face token
GPU: str = "A100-80GB"  # GPU of the jobs
CPU_CORES: float = 8.0  # cores for the data loader workers
MEMORY_MB: int = 32768  # container memory
TIMEOUT_SECONDS: int = 24 * 3600  # max duration of a job (Modal limit)
# Modal uploads the local MM-CAD module as /root/inference.py
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent.parent.parent
MMCAD_INFERENCE: Path = PROJECT_ROOT / "third_party" / "MMCAD" / "inference.py"

volume: modal.Volume = modal.Volume.from_name(VOLUME_NAME)
cache: modal.Volume = modal.Volume.from_name(
    CACHE_VOLUME_NAME, create_if_missing=True
)
# one image for every job: Open CASCADE for the preprocessing, the model
# libraries for training, testing, calibration and inference
image: modal.Image = (
    modal.Image.debian_slim(python_version="3.12")
    # system libraries that the OCP (OpenCASCADE) wheel needs on Linux
    .apt_install("libgl1", "libglu1-mesa", "libxrender1", "libxext6")
    .uv_pip_install("cadquery-ocp==8.0.1.1.0", "numpy>=2.0", "scipy==1.18.1")
    .uv_pip_install(
        "torch==2.15.0",
        "transformers==5.24.1",
        "peft==0.22.0",
        "huggingface_hub==2.5.0",
        "numpy==2.5.5",
        "pillow==13.0.0",
        "tensorboard==2.21.0",
        "jsonargparse==4.53.0",
        "pyyaml==6.0.4",
    )
    .env({"HF_HOME": str(CACHE_ROOT)})
    # relative config paths of a job point into the volume; the code stays
    # importable because /root is on the PYTHONPATH of Modal containers
    .workdir(VOLUME_ROOT.as_posix())
    .add_local_file(MMCAD_INFERENCE, "/root/inference.py")
    .add_local_python_source(
        "calibration",
        "config",
        "entrypoints",
        "model",
        "preprocessing",
        "training",
    )
)
# settings of every GPU job: `@app.function(**GPU_FUNCTION)`
GPU_FUNCTION: dict[str, object] = {
    "image": image,
    "gpu": GPU,
    "cpu": CPU_CORES,
    "memory": MEMORY_MB,
    "timeout": TIMEOUT_SECONDS,
    "volumes": {VOLUME_ROOT: volume, CACHE_ROOT: cache},
    "secrets": [modal.Secret.from_name(SECRET_NAME)],
}


def volume_path(path: Path) -> Path:
    """Returns a config path relative to the volume root.

    Args:
        path: absolute path under VOLUME_ROOT, or path relative to it.

    Returns:
        The path inside the volume, without the VOLUME_ROOT prefix.

    Raises:
        ValueError: if an absolute path is not under VOLUME_ROOT.
    """
    if not path.is_absolute():
        return path
    if not path.is_relative_to(VOLUME_ROOT):
        raise ValueError(f"path is not on the volume ({VOLUME_ROOT}): {path}")
    return path.relative_to(VOLUME_ROOT)


def copy_to_local(path: Path) -> Path:
    """Copies a volume file or directory to the container disk, in parallel.

    Args:
        path: absolute path under VOLUME_ROOT, or path relative to it.

    Returns:
        The path of the copy, under LOCAL_ROOT.
    """
    inside: Path = volume_path(path)
    source: Path = VOLUME_ROOT / inside
    start: float = time.perf_counter()
    files: list[Path] = (
        [source] if source.is_file()
        else [file for file in source.rglob("*") if file.is_file()]
    )

    def copy(file: Path) -> None:
        target: Path = LOCAL_ROOT / file.relative_to(VOLUME_ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(file, target)

    with ThreadPoolExecutor(COPY_THREADS) as pool:
        list(pool.map(copy, files))
    seconds: float = time.perf_counter() - start
    print(
        f"copied {len(files)} files of {source} in {seconds:.0f}s", flush=True
    )
    return LOCAL_ROOT / inside


def copy_data_to_local(data: DataConfig) -> DataConfig:
    """Copies labels, drawings and gallery to the container disk.

    Args:
        data: volume paths of the data.

    Returns:
        The same data, with the paths of the local copies.
    """
    return replace(
        data,
        labels=copy_to_local(data.labels),
        drawings_dir=copy_to_local(data.drawings_dir),
        geometry_dir=copy_to_local(data.geometry_dir),
    )


def launch(app: modal.App, function: modal.Function, config: object) -> None:
    """Starts a detached job and prints its call ID and app ID.

    The job keeps running when this process ends, so closing the terminal or
    turning off the computer does not stop it.

    Args:
        app: Modal app of the function.
        function: GPU function that receives the config.
        config: config of the job, with volume paths.
    """
    with modal.enable_output(), app.run(detach=True):
        call: modal.FunctionCall = function.spawn(config)
        # a detached run is found by its app ID, not by the app name
        app_id: str | None = app.app_id
    print(f"Started call {call.object_id}. Logs: modal app logs {app_id}")
