"""Embeds drawings and part poses, and scores each part by its best pose.

Used by validation, testing and inference. Embeddings are unit
vectors, so a score is a cosine similarity; a part scores its best candidate
pose.
"""

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from config.common import LoaderConfig
from model.encoders.cad import CADEncoder
from model.encoders.image import DinoEncoder, PaddingResizeTransform

PARTIAL_SUFFIX: str = ".partial"  # stem suffix of an unfinished .npz
NO_MATCH: str = "NO_MATCH"
MAX_RANKED: int = 10


def rank_parts(
    part_scores: torch.Tensor, part_ids: list[str], threshold: float
) -> list[list[str]]:
    """Return up to ten predictions per drawing, NO_MATCH included."""
    top = part_scores.topk(min(MAX_RANKED, len(part_ids)), dim=1)
    rankings: list[list[str]] = []
    for scores, indices in zip(top.values.tolist(), top.indices.tolist()):
        ranked = [part_ids[index] for index in indices]
        if scores[0] < threshold:
            ranked = [NO_MATCH, *ranked[: MAX_RANKED - 1]]
        rankings.append(ranked)
    return rankings


class _DrawingDataset(Dataset):
    """Drawing PNGs, as image encoder inputs."""

    def __init__(self, paths: list[Path], image_size: int) -> None:
        self.paths: list[Path] = paths
        self.transform: PaddingResizeTransform = PaddingResizeTransform(
            image_size
        )

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> torch.Tensor:
        with Image.open(self.paths[index]) as drawing:
            return self.transform(drawing)


class _PoseDataset(Dataset):
    """Every candidate pose of a list of parts, as CAD encoder inputs."""

    def __init__(self, part_ids: list[str], geometry_dir: Path) -> None:
        self.geometry_dir: Path = geometry_dir
        # (part index, part id, pose) of every pose
        self.entries: list[tuple[int, str, int]] = []
        for part_index, part_id in enumerate(part_ids):
            with np.load(geometry_dir / f"{part_id}.npz") as arrays:
                num_poses: int = len(arrays["face_features"])
            self.entries.extend(
                (part_index, part_id, pose) for pose in range(num_poses)
            )

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, index: int) -> tuple[dict[str, torch.Tensor], int]:
        part_index, part_id, pose = self.entries[index]
        with np.load(self.geometry_dir / f"{part_id}.npz") as arrays:
            return CADEncoder.load_inputs(arrays, pose), part_index


def gallery_part_ids(geometry_dir: Path) -> list[str]:
    """Lists the preprocessed parts of a gallery folder, sorted.

    Raises:
        ValueError: if the folder holds no preprocessed part.
    """
    part_ids: list[str] = sorted(
        path.stem
        for path in geometry_dir.glob("*.npz")
        if not path.stem.endswith(PARTIAL_SUFFIX)
    )
    if not part_ids:
        raise ValueError(f"no preprocessed part in {geometry_dir}")
    return part_ids


@torch.no_grad()
def embed_drawings(
    image_encoder: DinoEncoder,
    paths: list[Path],
    image_size: int,
    loader: LoaderConfig,
) -> torch.Tensor:
    """Embeds drawing PNGs.

    Args:
        image_encoder: drawing encoder, in eval mode.
        paths: drawing PNGs.
        image_size: side of the square drawing input of the encoder.
        loader: batching of the encoder.

    Returns:
        (N, D) drawing embeddings, on the CPU.
    """
    batches: DataLoader = DataLoader(
        _DrawingDataset(paths, image_size),
        batch_size=loader.batch_size,
        num_workers=loader.num_workers,
    )
    return torch.cat([image_encoder(pixels).cpu() for pixels in batches])


@torch.no_grad()
def embed_poses(
    cad_encoder: CADEncoder,
    part_ids: list[str],
    geometry_dir: Path,
    loader: LoaderConfig,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Embeds every candidate pose of the parts.

    Args:
        cad_encoder: CAD encoder, in eval mode.
        part_ids: parts with a preprocessed .npz in geometry_dir.
        geometry_dir: directory of the preprocessed part .npz files.
        loader: batching of the encoder.

    Returns:
        (M, D) pose embeddings on the CPU, and the (M,) index in part_ids of
        the part of each pose.
    """
    poses: list[torch.Tensor] = []
    pose_parts: list[torch.Tensor] = []
    for geometry, part_indices in DataLoader(
        _PoseDataset(part_ids, geometry_dir),
        batch_size=loader.batch_size,
        num_workers=loader.num_workers,
    ):
        poses.append(cad_encoder(geometry).cpu())
        pose_parts.append(part_indices)
    return torch.cat(poses), torch.cat(pose_parts)


def score_parts(
    drawings: torch.Tensor,
    poses: torch.Tensor,
    pose_parts: torch.Tensor,
    num_parts: int,
) -> torch.Tensor:
    """Scores each part with the similarity of its best pose.

    Args:
        drawings: (N, D) drawing embeddings.
        poses: (M, D) pose embeddings.
        pose_parts: (M,) part index of each pose.
        num_parts: number of parts P.

    Returns:
        (N, P) score of each part for each drawing.
    """
    similarities: torch.Tensor = drawings @ poses.T
    scores: torch.Tensor = torch.full(
        (len(drawings), num_parts), float("-inf")
    )
    return scores.scatter_reduce(
        1, pose_parts.expand(len(drawings), -1), similarities, reduce="amax"
    )
