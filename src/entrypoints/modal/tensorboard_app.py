"""Modal app serving TensorBoard on the training runs of the `cad-data` volume.

Each run writes its TensorBoard logs in `runs/<run_name>/` on the volume.
Separate from the training app: a web function has a fixed URL. Deploy once
(the URL is printed):

    uv run modal deploy src/entrypoints/modal/tensorboard_app.py
"""

from collections.abc import Callable, Iterable
from pathlib import Path

import modal
from tensorboard import program
from tensorboard.backend import application

VOLUME_NAME: str = "cad-data"  # volume with the training runs
VOLUME_ROOT: Path = Path("/data")  # where the volume is mounted
RUNS_DIR: Path = VOLUME_ROOT / "runs"  # TensorBoard log directory
IDLE_SECONDS: int = 5 * 60  # container stays up this long without requests
MAX_REQUESTS: int = 100  # requests one container serves at the same time

app: modal.App = modal.App("cad-tensorboard")
volume: modal.Volume = modal.Volume.from_name(VOLUME_NAME)
image: modal.Image = modal.Image.debian_slim(
    python_version="3.12"
).uv_pip_install("tensorboard==2.21.0")


class RunsReloadMiddleware:
    """WSGI middleware: reloads the volume on each page load.

    A running container sees only the volume state from its start, so
    TensorBoard shows new training logs only after a reload.
    """

    def __init__(self, app: Callable) -> None:
        """Wraps a WSGI app.

        Args:
            app: the TensorBoard WSGI app.
        """
        self.app: Callable = app

    def __call__(
        self, environ: dict, start_response: Callable
    ) -> Iterable[bytes]:
        """Reloads the volume on `/`, then runs the wrapped app."""
        if environ.get("PATH_INFO") == "/":
            try:
                volume.reload()
            # reload fails while TensorBoard has files open: keep the old state
            except Exception as error:
                print(f"volume reload failed: {error}")
        return self.app(environ, start_response)


@app.function(
    image=image,
    max_containers=1,
    scaledown_window=IDLE_SECONDS,
    volumes={VOLUME_ROOT: volume},
)
@modal.concurrent(max_inputs=MAX_REQUESTS)
@modal.wsgi_app()
def tensorboard() -> Callable:
    """Serves TensorBoard on the training runs of the volume."""
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    board = program.TensorBoard()
    board.configure(logdir=str(RUNS_DIR))
    data_provider, multiplexer = board._make_data_provider()
    return application.TensorBoardWSGIApp(
        board.flags,
        board.plugin_loaders,
        data_provider,
        board.assets_zip_provider,
        multiplexer,
        experimental_middlewares=[RunsReloadMiddleware],
    )._create_wsgi_app()
