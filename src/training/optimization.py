"""Optimizer and learning-rate schedule for training.

Only the LoRA adapters, the two projection heads and the loss temperature
train. The temperature has its own learning rate and no weight decay, as in
MM-CAD stage 1. The learning rate grows linearly during a short warmup, then
follows a cosine decay to zero.
"""

import math

import torch
import torch.nn as nn
from torch.optim.lr_scheduler import LambdaLR

from config.training import OptimizerConfig
from training.loss import SymmetricInfoNCELoss


def build_optimizer(
    image_encoder: nn.Module,
    cad_encoder: nn.Module,
    loss: SymmetricInfoNCELoss,
    config: OptimizerConfig,
) -> torch.optim.AdamW:
    """Builds AdamW over the trainable weights.

    Args:
        image_encoder: drawing encoder (frozen backbone, LoRA, head).
        cad_encoder: CAD encoder (frozen backbone, LoRA, head).
        loss: contrastive loss holding the learnable temperature.
        config: learning rates and weight decay.

    Returns:
        AdamW with two groups: encoder weights, then the temperature.
    """
    encoder_params: list[nn.Parameter] = [
        param
        for encoder in (image_encoder, cad_encoder)
        for param in encoder.parameters()
        if param.requires_grad
    ]
    return torch.optim.AdamW(
        [
            {
                "params": encoder_params,
                "lr": config.learning_rate,
                "weight_decay": config.weight_decay,
            },
            {
                "params": [loss.log_temperature],
                "lr": config.temperature_learning_rate,
                "weight_decay": 0.0,
            },
        ]
    )


def build_scheduler(
    optimizer: torch.optim.Optimizer, total_steps: int, warmup_fraction: float
) -> LambdaLR:
    """Builds the linear warmup + cosine decay schedule, stepped every batch.

    Args:
        optimizer: optimizer whose learning rates are scaled.
        total_steps: number of optimizer steps of the whole training.
        warmup_fraction: share of the steps with a linear warmup.

    Returns:
        A scheduler that scales every group by the same factor.
    """
    warmup_steps: int = max(1, math.ceil(warmup_fraction * total_steps))

    def factor(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        decay_steps: int = max(1, total_steps - warmup_steps)
        progress: float = (step - warmup_steps) / decay_steps
        return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))

    return LambdaLR(optimizer, factor)
