"""Training pairs: one drawing and one random pose of one copy of its part.

Each item holds a preprocessed drawing, the model inputs of its part and the
group id of the part. Drawings of the same part (same `part_ids`) share a group
id, so the loss can treat them as positives of each other, never as negatives.
The copy and the candidate pose are drawn at random every time an item is
loaded, so over the epochs every copy and pose is used.

A labels CSV can also have rows with an empty drawing_id: parts with no
drawing, used only as negatives. They become items with no drawing and a group
of their own, so they are never the positive of any drawing.
"""

import csv
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from model.encoders.cad import CADEncoder
from model.encoders.image import PaddingResizeTransform

NO_DRAWING: str = ""  # drawing_id of a labels CSV row of a negative part


def _read_rows(path: Path) -> list[dict[str, str]]:
    """Reads the rows of a labels CSV (drawing_id, space-separated ids)."""
    with path.open(newline="") as labels_file:
        return list(csv.DictReader(labels_file))


def read_labels(path: Path) -> dict[str, list[str]]:
    """Reads the drawings of a labels CSV, without the rows of no drawing.

    `read_negative_parts` reads the parts of the rows with no drawing.

    Args:
        path: labels CSV of the challenge.

    Returns:
        drawing_id -> part ids (all the copies of its part).
    """
    return {
        row["drawing_id"]: row["part_ids"].split()
        for row in _read_rows(path)
        if row["drawing_id"] != NO_DRAWING
    }


def read_negative_parts(path: Path) -> list[str]:
    """Reads the parts of the labels CSV rows that have no drawing.

    Args:
        path: labels CSV, e.g. written by `entrypoints.augmentation`.

    Returns:
        The part ids of those rows, in file order.
    """
    return [
        part
        for row in _read_rows(path)
        if row["drawing_id"] == NO_DRAWING
        for part in row["part_ids"].split()
    ]


def group_key(parts: list[str]) -> tuple[str, ...]:
    """Key of a part group: drawings with the same key show the same part."""
    return tuple(sorted(parts))


def _random_index(size: int) -> int:
    """Draws an index in [0, size) with the torch generator of the worker."""
    return int(torch.randint(size, ()).item())


class PairDataset(Dataset):
    """One item = one drawing and one pose of one copy of its part.

    The copy and the pose are random (training), or the first usable copy in
    its base pose 0 when `deterministic` is set (validation). A negative part
    is an item with no drawing: blank pixels and `has_drawing` False.
    """

    def __init__(
        self,
        labels: dict[str, list[str]],
        drawings_dir: Path,
        geometry_dir: Path,
        image_size: int,
        deterministic: bool = False,
        negative_parts: Sequence[str] = (),
    ) -> None:
        """Lists the items, their usable part copies and their groups.

        Args:
            labels: drawing_id -> part ids, from `read_labels`.
            drawings_dir: directory of the drawing PNGs.
            geometry_dir: directory of the preprocessed part .npz files.
            image_size: side of the square drawing input, in pixels.
            deterministic: always use the first copy and pose 0.
            negative_parts: parts with no drawing, from `read_negative_parts`.

        Raises:
            ValueError: if a drawing PNG is missing, or if no copy of a part
                has a preprocessed .npz.
        """
        self.drawings_dir: Path = drawings_dir
        self.geometry_dir: Path = geometry_dir
        self.image_size: int = image_size
        self.drawing_ids: list[str | None] = []  # None: a negative part
        self.part_ids: list[list[str]] = []
        self.group_ids: list[int] = []
        self.deterministic: bool = deterministic
        groups: dict[tuple[str, ...], int] = {}
        for drawing_id, parts in labels.items():
            if not (drawings_dir / f"{drawing_id}.png").is_file():
                raise ValueError(f"drawing PNG not found: {drawing_id}")
            self._add_item(
                drawing_id,
                parts,
                groups.setdefault(group_key(parts), len(groups)),
            )
        # one group per negative part, after the groups of the drawings
        for group_id, part in enumerate(negative_parts, start=len(groups)):
            self._add_item(None, [part], group_id)
        self.transform: PaddingResizeTransform = PaddingResizeTransform(
            image_size
        )

    def _add_item(
        self, drawing_id: str | None, parts: list[str], group_id: int
    ) -> None:
        """Adds an item with the copies of its part that have an .npz.

        Args:
            drawing_id: drawing of the item, or None for a negative part.
            parts: all the copies of the part.
            group_id: group of the part.

        Raises:
            ValueError: if no copy of the part has a preprocessed .npz.
        """
        copies: list[str] = [
            part
            for part in parts
            if (self.geometry_dir / f"{part}.npz").is_file()
        ]
        if not copies:
            raise ValueError(
                f"no preprocessed part for drawing {drawing_id}: {parts}"
            )
        self.drawing_ids.append(drawing_id)
        self.part_ids.append(copies)
        self.group_ids.append(group_id)

    def __len__(self) -> int:
        return len(self.drawing_ids)

    def __getitem__(self, index: int) -> dict:
        """Loads one drawing and one pose of one copy of its part.

        Args:
            index: item index.

        Returns:
            pixels (3, S, S) with S = image_size (zeros for a negative part),
            geometry as `CADEncoder.load_inputs` returns it, group_id, and
            has_drawing (False for a negative part).
        """
        drawing_id: str | None = self.drawing_ids[index]
        if drawing_id is None:
            # placeholder with the shape of a drawing, so the batch stacks
            pixels: torch.Tensor = torch.zeros(
                3, self.image_size, self.image_size
            )
        else:
            drawing_path: Path = self.drawings_dir / f"{drawing_id}.png"
            with Image.open(drawing_path) as drawing:
                pixels = self.transform(drawing)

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
            "has_drawing": drawing_id is not None,
        }
