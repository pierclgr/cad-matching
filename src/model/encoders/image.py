"""Drawing encoder: pretrained DINOv3 ViT, and its drawing preprocessing.

The CLS token after the final layer norm (`pooler_output`) goes through a
trainable linear head into the shared drawing-CAD space, then is normalized
to unit length. DINOv3 builds its rotary position encoding from the input
size at each call, so any height and width that are multiples of 16 work.

The DINOv3 image processor resizes to a 224x224 square, which stretches the
sheets and loses thin lines. `PaddingResizeTransform` resizes the long side
instead, keeps the aspect ratio and centres the sheet on a white square
canvas. The normalization is the one of the DINOv3 processor (ImageNet).
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageOps
from transformers import AutoModel
from transformers.utils.constants import (
    IMAGENET_DEFAULT_MEAN,
    IMAGENET_DEFAULT_STD,
)

from config.common import ModelConfig
from model.encoders.lora import add_lora


class DinoEncoder(nn.Module):
    """Frozen DINOv3 with LoRA and a projection head."""

    # DINOv3 backbones on Hugging Face (gated), by size name
    DINOV3_MODELS: dict[str, str] = {
        "small": "facebook/dinov3-vits16-pretrain-lvd1689m",
        "small_plus": "facebook/dinov3-vits16plus-pretrain-lvd1689m",
        "base": "facebook/dinov3-vitb16-pretrain-lvd1689m",
        "large": "facebook/dinov3-vitl16-pretrain-lvd1689m",
        "huge_plus": "facebook/dinov3-vith16plus-pretrain-lvd1689m",
        "7b": "facebook/dinov3-vit7b16-pretrain-lvd1689m",
    }
    # attention projections of the DINOv3 layers that get LoRA adapters
    LORA_TARGETS: list[str] = ["q_proj", "k_proj", "v_proj", "o_proj"]

    def __init__(
        self, network: nn.Module, model: ModelConfig, device: torch.device
    ) -> None:
        """Freezes a loaded network, adds LoRA and the trainable head.

        Args:
            network: DINOv3 ViT with its weights loaded, changed in place.
            model: adapter settings and size of the shared space.
            device: device the encoder runs on.
        """
        super().__init__()
        self.network: nn.Module = add_lora(
            network, self.LORA_TARGETS, model, device
        )
        self.head: nn.Linear = nn.Linear(
            network.config.hidden_size, model.shared_dim
        ).to(device)
        self.device: torch.device = device

    @classmethod
    def from_pretrained(
        cls, model: ModelConfig, device: torch.device
    ) -> "DinoEncoder":
        """Downloads (once) and wraps the backbone `model.image_backbone`.

        Raises:
            ValueError: if the backbone name is unknown.
        """
        if model.image_backbone not in cls.DINOV3_MODELS:
            raise ValueError(
                f"unknown DINOv3 backbone: {model.image_backbone} "
                f"(choose from {sorted(cls.DINOV3_MODELS)})"
            )
        network: nn.Module = AutoModel.from_pretrained(
            cls.DINOV3_MODELS[model.image_backbone]
        )
        return cls(network, model, device)

    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
        """Embeds (B, 3, H, W) preprocessed drawings as (B, D) unit vectors."""
        output = self.network(pixel_values=pixels.to(self.device))
        return F.normalize(self.head(output.pooler_output), dim=-1)


class PaddingResizeTransform:
    """Turns a drawing into a normalized (3, size, size) DINOv3 input."""

    PATCH_SIZE: int = 16  # DINOv3 ViT patch size
    WHITE: tuple[int, int, int] = (255, 255, 255)  # padding color
    MAX_PIXEL: float = 255.0  # maximum 8-bit channel value

    def __init__(self, size: int) -> None:
        """Sets the side of the square input, in pixels.

        Raises:
            ValueError: if size is not a positive multiple of PATCH_SIZE.
        """
        if size <= 0 or size % self.PATCH_SIZE != 0:
            raise ValueError(
                f"size must be a positive multiple of {self.PATCH_SIZE}: "
                f"{size}"
            )
        self.size: int = size
        self.mean: np.ndarray = np.array(
            IMAGENET_DEFAULT_MEAN, dtype=np.float32
        )
        self.std: np.ndarray = np.array(IMAGENET_DEFAULT_STD, dtype=np.float32)

    def __call__(self, image: Image.Image) -> torch.Tensor:
        """Resizes, pads and normalizes one drawing in any PIL mode."""
        image = image.convert("RGB")
        method: Image.Resampling = Image.Resampling.BILINEAR
        # Pillow rounds the short side to zero for very narrow images
        if image.width >= 2 * self.size * image.height:
            image = image.resize((self.size, 1), method)
        elif image.height >= 2 * self.size * image.width:
            image = image.resize((1, self.size), method)
        canvas: Image.Image = ImageOps.pad(
            image, (self.size, self.size), method=method, color=self.WHITE
        )
        pixels: np.ndarray = (
            np.asarray(canvas, dtype=np.float32) / self.MAX_PIXEL
        )
        pixels = (pixels - self.mean) / self.std
        return torch.from_numpy(pixels.transpose(2, 0, 1).copy())
