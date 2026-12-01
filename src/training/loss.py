"""Symmetric multi-positive InfoNCE loss with a learnable temperature.

For a batch of B parts and their drawings, the similarity table S[i, j]
(drawing i vs part j) is divided by the temperature. Each drawing must find
its part among the B parts (rows), and each part its drawing among the
drawings (columns); the two losses are averaged. A negative part has no
drawing: it is only a wrong part for every drawing, and has no column loss.

Items with the same group id show the same part, so every pair between them
is a positive, never a negative. Each row (and column) loss is
-log(sum of softmax probabilities over all its positives). With one positive
per row it is the CLIP / MM-CAD symmetric InfoNCE.

On the unscaled cosine scores a margin penalty separates the best positive
and best negative of each drawing around a learned NO_MATCH threshold.

The temperature setup follows MM-CAD stage 1: log-parametrized, with its
start value and clamp limits from `LossConfig`.
"""

import math

import torch
import torch.nn as nn

from config.training import LossConfig


class SymmetricInfoNCELoss(nn.Module):
    """Symmetric InfoNCE over a batch, with positives given by group ids."""

    def __init__(self, config: LossConfig) -> None:
        """Sets the learnable temperature and NO_MATCH threshold.

        Args:
            config: start values, temperature limits and threshold margin.
        """
        super().__init__()
        self.config: LossConfig = config
        self.threshold: nn.Parameter = nn.Parameter(
            torch.tensor(float(config.initial_threshold))
        )
        # log of the temperature, so the temperature stays positive
        self.log_temperature: nn.Parameter = nn.Parameter(
            torch.tensor(math.log(config.initial_temperature))
        )

    @property
    def temperature(self) -> torch.Tensor:
        """Current temperature, clamped to the config limits."""
        return self.log_temperature.exp().clamp(
            self.config.min_temperature, self.config.max_temperature
        )

    def forward(
        self,
        drawings: torch.Tensor,
        parts: torch.Tensor,
        group_ids: torch.Tensor,
        has_drawing: torch.Tensor,
    ) -> torch.Tensor:
        """Computes the loss of a batch.

        Args:
            drawings: (N, D) unit embeddings of the drawings of the parts
                with `has_drawing`, in batch order.
            parts: (B, D) unit part embeddings.
            group_ids: (B,) part group of each part (same group = same part).
            has_drawing: (B,) False for a negative part.

        Returns:
            Scalar loss.
        """
        scores: torch.Tensor = drawings @ parts.T
        logits: torch.Tensor = scores / self.temperature
        group_ids = group_ids.to(logits.device)
        has_drawing = has_drawing.to(logits.device)
        positives: torch.Tensor = (
            group_ids[has_drawing][:, None] == group_ids[None, :]
        )
        drawing_to_part: torch.Tensor = _multi_positive_nll(logits, positives)
        # a negative part has no drawing to find, so no column loss
        part_to_drawing: torch.Tensor = _multi_positive_nll(
            logits.T[has_drawing], positives.T[has_drawing]
        )
        contrastive = (drawing_to_part + part_to_drawing) / 2
        best_positive = scores.masked_fill(~positives, -torch.inf).amax(dim=1)
        best_negative = scores.masked_fill(positives, -torch.inf).amax(dim=1)
        # A row without negatives has best_negative = -inf and zero penalty.
        margin = self.config.threshold_margin
        threshold_loss = (
            (self.threshold + margin - best_positive).relu()
            + (best_negative + margin - self.threshold).relu()
        ).mean()
        return contrastive + self.config.threshold_weight * threshold_loss


def _multi_positive_nll(
    logits: torch.Tensor, positives: torch.Tensor
) -> torch.Tensor:
    """Mean over rows of -log(softmax probability mass on its positives)."""
    all_pairs: torch.Tensor = torch.logsumexp(logits, dim=1)
    positive_pairs: torch.Tensor = torch.logsumexp(
        logits.masked_fill(~positives, float("-inf")), dim=1
    )
    return (all_pairs - positive_pairs).mean()
