"""NO_MATCH threshold: below it, the best part of a drawing is not trusted.

Each labelled drawing is scored against every part of the gallery, as at
inference, twice: once with its correct parts (match present), once with all
of them hidden (match missing), as in a gallery where the part was removed.
The cutoff that best separates the two kinds of scores goes into a
"calibration" section of the checkpoint.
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
from model.retrieval import (
    embed_drawings,
    embed_poses,
    gallery_part_ids,
    score_parts,
)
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


def load_threshold(contents: dict, checkpoint: Path) -> NoMatchThreshold:
    """Reads the NO_MATCH threshold of a loaded checkpoint.

    Args:
        contents: checkpoint contents, from `load_checkpoint`.
        checkpoint: checkpoint path, for the error message.

    Returns:
        The threshold.

    Raises:
        ValueError: if the checkpoint has no calibration.
    """
    if CALIBRATION_KEY not in contents:
        raise ValueError(
            f"checkpoint has no NO_MATCH threshold: {checkpoint} "
            "(run calibration on it first)"
        )
    return NoMatchThreshold(contents[CALIBRATION_KEY]["threshold"])


def no_match_metrics(
    threshold: NoMatchThreshold,
    part_scores: torch.Tensor,
    part_ids: list[str],
    drawing_groups: torch.Tensor,
    part_groups: torch.Tensor,
    hidden_rows: Collection[int],
) -> tuple[float, float]:
    """Top-1 and MRR@10 of the predictions, with NO_MATCH as an answer.

    The drawings of `hidden_rows` lose their part (every copy) from their
    own candidates only, as in a gallery where the part was removed, so
    NO_MATCH is their right answer. The other drawings keep their part, and
    NO_MATCH is wrong for them. The predictions are ranked as at inference.

    Args:
        threshold: NO_MATCH cutoff of the checkpoint.
        part_scores: (N, P) score of each candidate part for each drawing.
        part_ids: id of each candidate part.
        drawing_groups: (N,) part group of each drawing.
        part_groups: (P,) part group of each candidate (-1: no drawing).
        hidden_rows: drawings whose part is hidden.

    Returns:
        Top-1 accuracy and MRR@10.
    """
    hidden: set[int] = set(hidden_rows)
    scores: torch.Tensor = part_scores.clone()
    groups: list[int] = drawing_groups.tolist()
    for row in hidden:
        scores[row, part_groups == groups[row]] = -math.inf
    part_group: dict[str, int] = dict(zip(part_ids, part_groups.tolist()))
    top1: float = 0.0
    reciprocal_ranks: float = 0.0
    for row, ranked in enumerate(threshold.rank(scores, part_ids)):
        hits: list[bool] = [
            name == NO_MATCH
            if row in hidden
            else part_group.get(name) == groups[row]
            for name in ranked
        ]
        if True in hits:
            rank: int = hits.index(True) + 1
            top1 += rank == 1
            reciprocal_ranks += 1 / rank
    return top1 / len(groups), reciprocal_ranks / len(groups)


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
        geometry_dir: preprocessed gallery .npz files, all candidates.
        loader: batching of the encoders.
        device: device the encoders run on.

    Returns:
        The threshold, the number of candidate parts and the calibration
        metrics.

    Raises:
        ValueError: if the gallery has no preprocessed part, a drawing has
            no candidate left once its parts are hidden, a drawing PNG is
            missing, or a part has no pose or a non-finite score.
        FileNotFoundError: if a listed part has no preprocessed .npz.
    """
    part_ids: list[str] = gallery_part_ids(geometry_dir)
    column: dict[str, int] = {
        part: index for index, part in enumerate(part_ids)
    }
    for part_id in set().union(*labels.values()):
        if part_id not in column:
            raise FileNotFoundError(
                f"preprocessed CAD part is missing: {part_id}"
            )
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
        "num_candidates": len(part_ids),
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
