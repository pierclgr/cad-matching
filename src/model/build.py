"""Builds the two pretrained encoders from the model settings."""

import torch

from config.common import ModelConfig
from model.encoders.cad import CADEncoder
from model.encoders.image import DinoEncoder


def build_encoders(
    model: ModelConfig, device: torch.device
) -> tuple[DinoEncoder, CADEncoder]:
    """Loads both pretrained backbones with LoRA and heads, in float32."""
    image_encoder: DinoEncoder = DinoEncoder.from_pretrained(model, device)
    cad_encoder: CADEncoder = CADEncoder.from_pretrained(model, device)
    return image_encoder.float(), cad_encoder.float()
