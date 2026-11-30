"""Training pairs: one drawing and one random pose of one copy of its part.

Each item holds a preprocessed drawing, the model inputs of its part and the
group id of the part. Drawings of the same part (same `part_ids`) share a group
id, so the loss can treat them as positives of each other, never as negatives.
The copy and the candidate pose are drawn at random every time an item is
loaded, so over the epochs every copy and pose is used.
"""

import csv
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from model.encoders.cad import CADEncoder
from model.encoders.image import PaddingResizeTransform


def read_labels(path: Path) -> dict[str, list[str]]:
    """Reads a labels CSV (drawing_id, space-separated part_ids).

    Args:
        path: labels CSV of the challenge.

    Returns:
        drawing_id -> part ids (all the copies of its part).
    """
    with path.open(newline="") as labels_file:
        return {
            row["drawing_id"]: row["part_ids"].split()
            for row in csv.DictReader(labels_file)
        }


def group_key(parts: list[str]) -> tuple[str, ...]:
    """Key of a part group: drawings with the same key show the same part."""
    return tuple(sorted(parts))


def _random_index(size: int) -> int:
    """Draws an index in [0, size) with the torch generator of the worker."""
    return int(torch.randint(size, ()).item())


class PairDataset(Dataset):
    """One item = one drawing and one pose of one copy of its part.

    The copy and the pose are random (training), or the first usable copy in
    its base pose 0 when `deterministic` is set (validation).
    """

    def __init__(
        self,
        labels: dict[str, list[str]],
        drawings_dir: Path,
        geometry_dir: Path,
        image_size: int,
        deterministic: bool = False,
    ) -> None:
        """Lists the drawings, their usable part copies and their groups.

        Args:
            labels: drawing_id -> part ids, from `read_labels`.
            drawings_dir: directory of the drawing PNGs.
            geometry_dir: directory of the preprocessed part .npz files.
            image_size: side of the square drawing input, in pixels.
            deterministic: always use the first copy and pose 0.

        Raises:
            ValueError: if a drawing PNG is missing, or if no copy of its part
                has a preprocessed .npz.
        """
        self.drawings_dir: Path = drawings_dir
        self.geometry_dir: Path = geometry_dir
        self.drawing_ids: list[str] = []
        self.part_ids: list[list[str]] = []
        self.group_ids: list[int] = []
        self.deterministic: bool = deterministic
        groups: dict[tuple[str, ...], int] = {}
        for drawing_id, parts in labels.items():
            if not (drawings_dir / f"{drawing_id}.png").is_file():
                raise ValueError(f"drawing PNG not found: {drawing_id}")
            copies: list[str] = [
                part
                for part in parts
                if (geometry_dir / f"{part}.npz").is_file()
            ]
            if not copies:
                raise ValueError(
                    f"no preprocessed part for drawing {drawing_id}: {parts}"
                )
            self.drawing_ids.append(drawing_id)
            self.part_ids.append(copies)
            self.group_ids.append(
                groups.setdefault(group_key(parts), len(groups))
            )
        self.transform: PaddingResizeTransform = PaddingResizeTransform(
            image_size
        )

    def __len__(self) -> int:
        return len(self.drawing_ids)

    def __getitem__(self, index: int) -> dict:
        """Loads one drawing and one pose of one copy of its part.

        Args:
            index: drawing index.

        Returns:
            pixels (3, S, S) with S = image_size, geometry as
            `CADEncoder.load_inputs` returns it, and group_id.
        """
        drawing_path: Path = (
            self.drawings_dir / f"{self.drawing_ids[index]}.png"
        )
        with Image.open(drawing_path) as drawing:
            pixels: torch.Tensor = self.transform(drawing)

        copies: list[str] = self.part_ids[index]
        part_id: str = copies[
            0 if self.deterministic else _random_index(len(copies))
        ]
        with np.load(self.geometry_dir / f"{part_id}.npz") as arrays:
            pose: int = (
                0
                if self.deterministic
                else _random_index(len(arrays["face_features"]))
            )
            geometry: dict[str, torch.Tensor] = CADEncoder.load_inputs(
                arrays, pose
            )
        return {
            "pixels": pixels,
            "geometry": geometry,
            "group_id": self.group_ids[index],
        }
