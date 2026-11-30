"""LoRA adapters on a frozen pretrained network."""

import torch
import torch.nn as nn
from peft import LoraConfig, inject_adapter_in_model

from config.common import ModelConfig


def add_lora(
    network: nn.Module,
    targets: list[str],
    model: ModelConfig,
    device: torch.device,
) -> nn.Module:
    """Freezes a network and adds LoRA adapters to its target layers.

    Only the adapter weights of the network are trainable.

    Args:
        network: pretrained network, changed in place.
        targets: names of the layers that get an adapter.
        model: rank, alpha and dropout of the adapters.
        device: device the network runs on.

    Returns:
        The network, in eval mode.
    """
    network.to(device).eval().requires_grad_(False)
    adapter: LoraConfig = LoraConfig(
        r=model.lora_rank,
        lora_alpha=model.lora_alpha,
        lora_dropout=model.lora_dropout,
        target_modules=targets,
    )
    inject_adapter_in_model(adapter, network)
    return network.to(device)
