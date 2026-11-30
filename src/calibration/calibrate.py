"""NO_MATCH threshold: below it, the best part of a drawing is not trusted.

Each labelled drawing is scored against the parts of all the labelled
drawings twice: once with its correct parts (match present), once with all
of them hidden (match missing). The cutoff that best separates the two kinds
of scores goes into a "calibration" section of the checkpoint.
"""

import csv
import math
from collections import Counter
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from io import StringIO
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch

from config.common import LoaderConfig
from model.retrieval import embed_drawings, embed_poses, score_parts
from training.checkpointing import load_checkpoint

NO_MATCH: str = "NO_MATCH"  # prediction when the part is not in the gallery
MAX_RANKED: int = 10  # predictions per drawing, NO_MATCH included
CALIBRATION_KEY: str = "calibration"  # checkpoint section of the threshold


@dataclass(frozen=True)
class NoMatchThreshold:
    """Cutoff on the best part score, below which NO_MATCH comes first."""

    value: float  # lowest best part score that is trusted

    @classmethod
    def fit(
        cls, present_scores: Sequence[float], missing_scores: Sequence[float]
    ) -> "NoMatchThreshold":
        """Picks the cutoff with the most correct answers.

        A present score is correct when it passes the cutoff (score >=
        cutoff), a missing score when it does not.

        Args:
            present_scores: best part score of each drawing, match included.
            missing_scores: best part score of each drawing, match hidden.

        Returns:
            The threshold.

        Raises:
            ValueError: if the two lists are empty or of different lengths,
                or a score is not finite.
        """
        if len(present_scores) != len(missing_scores) or not present_scores:
            raise ValueError(
                "calibration needs one score of each kind per drawing"
            )
        present: list[float] = [float(score) for score in present_scores]
        missing: list[float] = [float(score) for score in missing_scores]
        if not all(map(math.isfinite, present + missing)):
            raise ValueError("calibration scores must be finite")
        # change of the correct answers when the cutoff moves above a score
        changes: Counter[float] = Counter(missing)
        changes.subtract(present)
        scores: list[float] = sorted(changes)
        cutoff: float = scores[0]
        correct: int = len(present)  # at this cutoff all scores pass
        best_correct: int = correct
        for index, score in enumerate(scores):
            correct += changes[score]
            if correct <= best_correct:
                continue
            best_correct = correct
            cutoff = math.nextafter(score, math.inf)
            if index + 1 < len(scores):
                # halfway to the next score, but always above this one
                midpoint: float = score + (scores[index + 1] - score) / 2
                cutoff = max(midpoint, cutoff)
        return cls(cutoff)

    def rank(
        self, part_scores: torch.Tensor, part_ids: list[str]
    ) -> list[list[str]]:
        """Ranks the parts for each drawing, best first.

        When the best part scores below the cutoff, NO_MATCH comes first,
        then the best parts.

        Args:
            part_scores: (N, P) score of each part for each drawing.
            part_ids: id of each part.

        Returns:
            Up to MAX_RANKED predictions per drawing, NO_MATCH included.
        """
        top = part_scores.topk(min(MAX_RANKED, len(part_ids)), dim=1)
        rankings: list[list[str]] = []
        for scores, indices in zip(top.values.tolist(), top.indices.tolist()):
            ranked: list[str] = [part_ids[index] for index in indices]
            if not scores or scores[0] < self.value:
                ranked = [NO_MATCH, *ranked[: MAX_RANKED - 1]]
            rankings.append(ranked)
        return rankings


def read_calibration_labels(path: Path) -> dict[str, set[str]]:
    """Reads the drawings and their matching part ids from a labels CSV.

    Args:
        path: labels CSV (drawing_id, space-separated part_ids).

    Returns:
        drawing_id -> ids of all the copies of its part.

    Raises:
        ValueError: if a column is missing, an id is not a plain file name,
            a drawing repeats, has no part or lists NO_MATCH, or the CSV has
            no drawing.
    """
    reader = csv.DictReader(StringIO(path.read_text(encoding="utf-8-sig")))
    if not {"drawing_id", "part_ids"} <= set(reader.fieldnames or []):
        raise ValueError("CSV must contain drawing_id and part_ids columns")
    labels: dict[str, set[str]] = {}
    for row in reader:
        drawing: str = (row["drawing_id"] or "").strip()
        parts: set[str] = set((row["part_ids"] or "").split())
        if any(
            Path(name).name != name or name in {"", ".", ".."}
            for name in (drawing, *parts)
        ):
            raise ValueError(
                f"invalid drawing or CAD identifier on row {reader.line_num}"
            )
        if drawing in labels or not parts or NO_MATCH in parts:
            raise ValueError(
                "expected a unique drawing and its CAD matches on row "
                f"{reader.line_num}"
            )
        labels[drawing] = parts
    if not labels:
        raise ValueError("calibration CSV contains no drawings")
    return labels


def calibrate_checkpoint(
    checkpoint: Path,
    labels: Mapping[str, Collection[str]],
    drawings_dir: Path,
    geometry_dir: Path,
    loader: LoaderConfig,
    device: torch.device,
) -> dict:
    """Fits the NO_MATCH threshold of a checkpoint on labelled drawings.

    Args:
        checkpoint: epoch_XXX.pt or best.pt.
        labels: drawing_id -> ids of all the copies of its part.
        drawings_dir: drawing PNGs of the labels.
        geometry_dir: preprocessed part .npz files.
        loader: batching of the encoders.
        device: device the encoders run on.

    Returns:
        The threshold, the candidate part ids and the calibration metrics.

    Raises:
        ValueError: if a drawing has no candidate left once its parts are
            hidden, a drawing PNG is missing, or a part has no pose or a
            non-finite score.
        FileNotFoundError: if a listed part has no preprocessed .npz.
    """
    part_ids: list[str] = sorted(set().union(*labels.values()))
    column: dict[str, int] = {
        part: index for index, part in enumerate(part_ids)
    }
    # hidden[i, j]: part j is a correct part of drawing i
    hidden: torch.Tensor = torch.zeros(
        len(labels), len(part_ids), dtype=torch.bool
    )
    for row, parts in enumerate(labels.values()):
        hidden[row, [column[part] for part in parts]] = True
    if hidden.all(dim=1).any():
        raise ValueError(
            "at least one drawing has no candidate after hiding all correct "
            "copies"
        )
    paths: list[Path] = [drawings_dir / f"{drawing}.png" for drawing in labels]
    for path in paths:
        if not path.is_file():
            raise ValueError(f"drawing PNG not found: {path}")
    for part_id in part_ids:
        if not (geometry_dir / f"{part_id}.npz").is_file():
            raise FileNotFoundError(
                f"preprocessed CAD part is missing: {part_id}"
            )

    image_encoder, cad_encoder, _, model, _ = load_checkpoint(
        checkpoint, device
    )
    drawings: torch.Tensor = embed_drawings(
        image_encoder, paths, model.image_size, loader
    )
    poses, pose_parts = embed_poses(
        cad_encoder, part_ids, geometry_dir, loader
    )
    scores: torch.Tensor = score_parts(
        drawings, poses, pose_parts, len(part_ids)
    )
    num_poses: list[int] = torch.bincount(
        pose_parts, minlength=len(part_ids)
    ).tolist()
    finite: list[bool] = torch.isfinite(scores).all(dim=0).tolist()
    for part_id, part_poses, part_finite in zip(part_ids, num_poses, finite):
        if not part_poses:
            raise ValueError(f"CAD part has no candidate poses: {part_id}")
        if not part_finite:
            raise ValueError(f"non-finite similarity for CAD part: {part_id}")
    present: list[float] = scores.max(dim=1).values.tolist()
    missing: list[float] = (
        scores.masked_fill(hidden, -math.inf).max(dim=1).values.tolist()
    )
    threshold: NoMatchThreshold = NoMatchThreshold.fit(present, missing)
    accepted: int = sum(score >= threshold.value for score in present)
    rejected: int = sum(score < threshold.value for score in missing)
    count: int = len(labels)
    return {
        "threshold": threshold.value,
        "candidate_ids": part_ids,
        "num_drawings": count,
        "match_present_acceptance": accepted / count,
        "match_missing_recall": rejected / count,
        "accuracy": (accepted + rejected) / (2 * count),
    }


def add_calibration(checkpoint: Path, result: dict) -> None:
    """Adds a calibration result to a checkpoint, replacing any older one.

    Writes a temporary file next to the checkpoint, then renames it, so a
    stopped job never leaves a broken checkpoint.

    Args:
        checkpoint: epoch_XXX.pt or best.pt to update.
        result: output of `calibrate_checkpoint`.
    """
    contents: dict = torch.load(
        checkpoint, map_location="cpu", weights_only=True
    )
    contents[CALIBRATION_KEY] = result
    with NamedTemporaryFile(dir=checkpoint.parent, delete=False) as file:
        temporary: Path = Path(file.name)
    try:
        torch.save(contents, temporary)
        temporary.replace(checkpoint)
    finally:
        temporary.unlink(missing_ok=True)


def format_result(result: dict) -> str:
    """One-line summary of a calibration result."""
    return (
        f"cutoff {result['threshold']:.6f}  "
        f"match present accepted {result['match_present_acceptance']:.1%}  "
        f"match missing detected {result['match_missing_recall']:.1%}"
    )
