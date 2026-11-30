"""Puts STEP files in their canonical pose and extracts their features.

Writes one `<part_id>.npz` per STEP file. Files already done are skipped, so
a stopped run can be restarted.

Each .npz holds, with C the number of candidate poses (1 when unique):
    face_features (C, 192, 16), face_centroids (C, 192, 3),
    face_normals (C, 192, 3)  -> features in each candidate pose
    edge_to_faces (512, 2), face_mask (192,), num_faces, num_edges
    topology (n, n, 3)        -> pairwise face topology, n = num_faces (the
                                 same for every pose; BRepFormer attention)
    rotations (C, 3, 3)       -> input pose to candidate pose: R @ (p - centre)
    centre (3,), variances (3,), skewness (3,)
"""

import time
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from OCP.TopoDS import TopoDS_Shape

from preprocessing.brep_extractor import BRepExtractor
from preprocessing.canonical_pose import CanonicalPose
from preprocessing.topology import FaceTopology


class GeometryPreprocessor:
    """Converts STEP solids into cached CAD encoder inputs."""

    # arrays that change with the pose, stacked over the candidate poses
    POSE_KEYS: tuple[str, ...] = ("face_features", *BRepExtractor.VECTOR_KEYS)

    def __init__(self, out_dir: Path) -> None:
        """Sets the directory for the processed parts."""
        self.out_dir: Path = out_dir

    def process_parts(
        self, paths: list[Path], workers: int | None
    ) -> Iterator[dict[str, str]]:
        """Processes parts in parallel and yields the result of each part."""
        self.out_dir.mkdir(parents=True, exist_ok=True)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(self.process_part, path) for path in paths]
            for future in as_completed(futures):
                yield future.result()

    @classmethod
    def build_part_arrays(cls, shape: TopoDS_Shape) -> dict[str, np.ndarray]:
        """Builds the arrays saved for one part.

        Args:
            shape: solid in its input pose.

        Returns:
            The arrays described in the module docstring.

        Raises:
            ValueError: if the solid has no surface or no face.
        """
        pose: CanonicalPose = CanonicalPose.from_shape(shape)
        base: dict[str, np.ndarray] | None = (
            BRepExtractor.extract_brep_features(pose.apply(shape))
        )
        if base is None:
            raise ValueError("solid has no readable face")

        poses: list[dict[str, np.ndarray]] = [
            BRepExtractor.apply_signed_permutation(base, candidate)
            for candidate in pose.candidates
        ]
        arrays: dict[str, np.ndarray] = {
            key: value
            for key, value in base.items()
            if key not in cls.POSE_KEYS
        }
        for key in cls.POSE_KEYS:
            arrays[key] = np.stack([features[key] for features in poses])
        arrays["topology"] = FaceTopology.compute(
            base["edge_to_faces"],
            base["face_centroids"],
            base["face_normals"],
            int(base["num_faces"]),
        )
        arrays["rotations"] = pose.candidates @ pose.rotation
        arrays["centre"] = pose.centre
        arrays["variances"] = pose.variances
        arrays["skewness"] = pose.skewness
        return arrays

    def process_part(self, step_path: Path) -> dict[str, str]:
        """Processes one STEP file and saves its .npz.

        Args:
            step_path: STEP file of the part.

        Returns:
            The result of the part: part_id, status ("ok" or "failed"),
            seconds and error.
        """
        start: float = time.perf_counter()
        row: dict[str, str] = {
            "part_id": step_path.stem, "status": "ok", "error": ""
        }
        try:
            shape: TopoDS_Shape = BRepExtractor.read_step(step_path)
            arrays: dict[str, np.ndarray] = self.build_part_arrays(shape)
            # write then rename, so a stopped run never leaves a broken file
            partial: Path = self.out_dir / f"{step_path.stem}.partial.npz"
            np.savez_compressed(partial, **arrays)
            partial.rename(self.out_dir / f"{step_path.stem}.npz")
        except Exception as error:
            row["status"] = "failed"
            row["error"] = repr(error)
        row["seconds"] = f"{time.perf_counter() - start:.3f}"
        return row

    def list_todo(
        self, source: Path, limit: int | None
    ) -> tuple[list[Path], int]:
        """Lists the STEP files that have no .npz yet.

        Args:
            source: one .step file, or a folder of .step files.
            limit: keep only the first N files of a folder (None for all).

        Returns:
            The files to process, and the number of files already done.

        Raises:
            FileNotFoundError: if the source does not exist.
        """
        if not source.exists():
            raise FileNotFoundError(f"STEP file or folder not found: {source}")
        steps: list[Path] = (
            [source]
            if source.is_file()
            else sorted(source.glob("*.step"))[:limit]
        )
        todo: list[Path] = [
            path
            for path in steps
            if not (self.out_dir / f"{path.stem}.npz").exists()
        ]
        return todo, len(steps) - len(todo)

    @staticmethod
    def format_row(row: dict[str, str]) -> str:
        """Returns a one-line progress message for the result of a part."""
        return (
            f"{row['part_id']} {row['status']} {row['seconds']}s "
            f"{row['error']}"
        )
