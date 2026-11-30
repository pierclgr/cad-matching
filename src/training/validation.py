"""Validation after each epoch, on the validation set only.

Three metrics:
    loss   contrastive loss on the validation pairs (first copy, pose 0)
    top1   share of validation drawings whose first ranked part is correct
    mrr10  mean reciprocal rank of the first correct part in the top 10

Retrieval ranks each validation drawing against the parts of the validation
set (every copy, every candidate pose), or against given candidates such as
the whole gallery. A part scores its best pose, and any copy of the drawing's
part counts as correct.
"""

from dataclasses import dataclass

import torch
from torch.utils.data import DataLoader

from config.common import LoaderConfig
from model.encoders.cad import CADEncoder
from model.encoders.image import DinoEncoder
from model.retrieval import embed_poses, score_parts
from training.dataset import PairDataset
from training.loss import SymmetricInfoNCELoss

TOP_K: int = 10  # ranks counted by the MRR
METRIC_PREFIX: str = "val/"  # of the metric names in configs and TensorBoard


@dataclass(frozen=True)
class ValidationMetrics:
    """Metrics of one validation round."""

    loss: float  # contrastive loss on the validation pairs
    top1: float  # top-1 accuracy of the retrieval
    mrr10: float  # mean reciprocal rank over the top 10


@dataclass(frozen=True)
class DatasetScores:
    """Loss and retrieval scores of the drawings of a dataset."""

    loss: float  # mean contrastive loss on the pairs
    scores: torch.Tensor  # (N, P) score of each candidate for each drawing
    part_ids: list[str]  # id of each candidate part
    drawing_groups: torch.Tensor  # (N,) part group of each drawing
    part_groups: torch.Tensor  # (P,) group of each candidate (-1: none)


def retrieval_metrics(
    part_scores: torch.Tensor,
    drawing_groups: torch.Tensor,
    part_groups: torch.Tensor,
) -> tuple[float, float]:
    """Ranks parts for each drawing and computes top-1 and MRR@10.

    Args:
        part_scores: (N, P) score of each part for each drawing.
        drawing_groups: (N,) part group of each drawing.
        part_groups: (P,) part group of each part.

    Returns:
        Top-1 accuracy and MRR@10.
    """
    ranked: torch.Tensor = part_scores.topk(
        min(TOP_K, len(part_groups)), dim=1
    ).indices
    correct: torch.Tensor = part_groups[ranked] == drawing_groups[:, None]
    first_correct: torch.Tensor = correct.float().argmax(dim=1)
    reciprocal_rank: torch.Tensor = torch.where(
        correct.any(dim=1), 1.0 / (first_correct + 1).float(), 0.0
    )
    return correct[:, 0].float().mean().item(), reciprocal_rank.mean().item()


@torch.no_grad()
def score_dataset(
    dataset: PairDataset,
    image_encoder: DinoEncoder,
    cad_encoder: CADEncoder,
    loss_fn: SymmetricInfoNCELoss,
    loader: LoaderConfig,
    candidates: list[str] | None = None,
) -> DatasetScores:
    """Computes the loss and scores every drawing against the candidates.

    Args:
        dataset: labelled pairs, built with `deterministic=True`.
        image_encoder: drawing encoder.
        cad_encoder: CAD encoder.
        loss_fn: contrastive loss (its current temperature is used).
        loader: batching of the pairs and of the poses.
        candidates: parts to rank, in `dataset.geometry_dir` (None: every
            copy of the dataset parts). A part outside the dataset is never
            correct.

    Returns:
        The loss and the scores, with the groups of drawings and parts.
    """
    image_encoder.eval()
    cad_encoder.eval()
    drawing_batches: list[torch.Tensor] = []
    loss_sum: float = 0.0
    for batch in DataLoader(
        dataset, batch_size=loader.batch_size, num_workers=loader.num_workers
    ):
        drawings: torch.Tensor = image_encoder(batch["pixels"])
        parts: torch.Tensor = cad_encoder(batch["geometry"])
        loss: torch.Tensor = loss_fn(drawings, parts, batch["group_id"])
        loss_sum += loss.item() * len(drawings)
        drawing_batches.append(drawings.cpu())

    # every copy of every dataset part, with the group of its drawing
    part_group: dict[str, int] = {
        part_id: group
        for copies, group in zip(dataset.part_ids, dataset.group_ids)
        for part_id in copies
    }
    part_ids: list[str] = (
        sorted(part_group) if candidates is None else candidates
    )
    poses, pose_parts = embed_poses(
        cad_encoder, part_ids, dataset.geometry_dir, loader
    )
    return DatasetScores(
        loss=loss_sum / len(dataset),
        scores=score_parts(
            torch.cat(drawing_batches), poses, pose_parts, len(part_ids)
        ),
        part_ids=part_ids,
        drawing_groups=torch.tensor(dataset.group_ids),
        # group -1 matches no drawing
        part_groups=torch.tensor(
            [part_group.get(part_id, -1) for part_id in part_ids]
        ),
    )


def validate(
    dataset: PairDataset,
    image_encoder: DinoEncoder,
    cad_encoder: CADEncoder,
    loss_fn: SymmetricInfoNCELoss,
    loader: LoaderConfig,
    candidates: list[str] | None = None,
) -> ValidationMetrics:
    """Computes the validation loss, top-1 and MRR@10.

    Args:
        dataset: validation pairs, built with `deterministic=True`.
        image_encoder: drawing encoder.
        cad_encoder: CAD encoder.
        loss_fn: contrastive loss (its current temperature is used).
        loader: batching of the pairs and of the poses.
        candidates: parts to rank (None: every copy of the dataset parts).

    Returns:
        The validation metrics.
    """
    scored: DatasetScores = score_dataset(
        dataset, image_encoder, cad_encoder, loss_fn, loader, candidates
    )
    top1, mrr10 = retrieval_metrics(
        scored.scores, scored.drawing_groups, scored.part_groups
    )
    return ValidationMetrics(loss=scored.loss, top1=top1, mrr10=mrr10)
