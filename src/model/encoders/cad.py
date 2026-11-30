"""CAD encoder: the pretrained MM-CAD BRepFormer, producing part embeddings.

The frozen BRepFormer (with LoRA adapters) gives a 768-d vector, which a
trainable linear head maps into the shared drawing-CAD space.

The pairwise face topology (attention-bias input) is precomputed by the
geometry preprocessing and stored in each .npz, so the forward pass runs the
BRepFormer layers with it instead of MM-CAD `forward`, which would compute it
again with a slow Python BFS at every call.

The network and the input preparation come from MM-CAD `inference.py`
(submodule in `third_party/MMCAD`). Weights and face normalization stats come
from the MM-CAD release on Hugging Face. Only the B-Rep tower of the
checkpoint is loaded.
"""

from collections.abc import Mapping
from functools import cache

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from inference import BRepFormerEncoder, load_brep_stats, prepare_brep

from config.common import ModelConfig
from model.encoders.lora import add_lora

HF_REPO: str = "exanos/MMCAD"  # MM-CAD release (dataset repository)
STATS_FILE: str = "checkpoints/brep_norm_stats_v4.npz"  # face feature stats


@cache
def face_stats() -> tuple[np.ndarray, np.ndarray]:
    """Downloads (once per process) the released face feature mean and std."""
    return load_brep_stats(
        hf_hub_download(HF_REPO, STATS_FILE, repo_type="dataset")
    )


class CADEncoder(nn.Module):
    """Frozen MM-CAD BRepFormer with LoRA and a projection head."""

    # released B-Rep checkpoints, by size name (MM-CAD releases only one)
    CAD_CHECKPOINTS: dict[str, str] = {
        "base": "checkpoints/baseline_trimodal_v4.pth",
    }
    CHECKPOINT_PREFIX: str = "brep_encoder."  # keys of the B-Rep tower
    BACKBONE_DIM: int = 768  # size of the BRepFormer output (MM-CAD space)
    # arrays stacked over the candidate poses in a preprocessed .npz
    POSE_KEYS: tuple[str, ...] = (
        "face_features", "face_centroids", "face_normals"
    )
    # arrays shared by all the candidate poses
    SHARED_KEYS: tuple[str, ...] = ("edge_to_faces", "face_mask")
    TOPOLOGY_KEY: str = "topology"  # (n, n, 3) face topology block in a .npz
    MAX_FACES: int = 192  # faces kept by the pretrained BRepFormer
    # attention projections of the BRepFormer layers that get LoRA adapters
    LORA_TARGETS: list[str] = ["q_proj", "k_proj", "v_proj", "out_proj"]

    def __init__(
        self,
        network: BRepFormerEncoder,
        model: ModelConfig,
        device: torch.device,
    ) -> None:
        """Freezes a loaded network, adds LoRA and the trainable head.

        Args:
            network: BRepFormer with its weights loaded, changed in place.
            model: adapter settings and size of the shared space.
            device: device the encoder runs on.
        """
        super().__init__()
        self.network: BRepFormerEncoder = add_lora(
            network, self.LORA_TARGETS, model, device
        )
        self.head: nn.Linear = nn.Linear(
            self.BACKBONE_DIM, model.shared_dim
        ).to(device)
        self.device: torch.device = device

    @classmethod
    def from_pretrained(
        cls, model: ModelConfig, device: torch.device
    ) -> "CADEncoder":
        """Downloads (once) and wraps the B-Rep encoder `model.cad_backbone`.

        Raises:
            ValueError: if the backbone name is unknown.
            RuntimeError: if the checkpoint keys do not match the network.
        """
        if model.cad_backbone not in cls.CAD_CHECKPOINTS:
            raise ValueError(
                f"unknown CAD backbone: {model.cad_backbone} "
                f"(choose from {sorted(cls.CAD_CHECKPOINTS)})"
            )
        path: str = hf_hub_download(
            HF_REPO,
            cls.CAD_CHECKPOINTS[model.cad_backbone],
            repo_type="dataset",
        )
        checkpoint: dict = torch.load(
            path, map_location="cpu", weights_only=True, mmap=True
        )
        state: dict[str, torch.Tensor] = checkpoint.get(
            "model_state_dict", checkpoint
        )
        network: BRepFormerEncoder = BRepFormerEncoder()
        # strict load: fails on any missing or unexpected B-Rep key
        network.load_state_dict(
            {
                key.removeprefix(cls.CHECKPOINT_PREFIX): value
                for key, value in state.items()
                if key.startswith(cls.CHECKPOINT_PREFIX)
            },
            strict=True,
        )
        face_stats()  # download now, before the data loader workers start
        return cls(network, model, device)

    @classmethod
    def load_inputs(
        cls, arrays: Mapping[str, np.ndarray], pose: int
    ) -> dict[str, torch.Tensor]:
        """Builds the model inputs of one pose of a preprocessed part.

        Args:
            arrays: contents of a .npz written by the geometry preprocessing.
            pose: index of the candidate pose.

        Returns:
            MM-CAD `prepare_brep` inputs plus the "topology" padded to
            (192, 192, 3), without the batch dimension.
        """
        raw: dict[str, np.ndarray] = {
            **{key: arrays[key][pose] for key in cls.POSE_KEYS},
            **{key: arrays[key] for key in cls.SHARED_KEYS},
        }
        inputs: dict[str, torch.Tensor] = {
            key: value[0]
            for key, value in prepare_brep(raw, *face_stats()).items()
        }
        block: np.ndarray = arrays[cls.TOPOLOGY_KEY]
        topology: torch.Tensor = torch.zeros(cls.MAX_FACES, cls.MAX_FACES, 3)
        topology[: len(block), : len(block)] = torch.from_numpy(block)
        inputs[cls.TOPOLOGY_KEY] = topology
        return inputs

    def forward(self, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
        """Embeds a batch of `load_inputs` outputs as (B, D) unit vectors.

        Same computation as MM-CAD `BRepFormerEncoder.forward`, except that
        the pairwise topology comes from the inputs.
        """
        net: BRepFormerEncoder = self.network
        face_mask: torch.Tensor = inputs["face_mask"].to(self.device)
        batch_size: int = len(face_mask)
        tokens: torch.Tensor = torch.cat(
            [
                net.cls_token.expand(batch_size, -1, -1),
                net.face_proj(inputs["face_features"].to(self.device)),
            ],
            dim=1,
        )
        mask: torch.Tensor = torch.cat(
            [torch.ones(batch_size, 1, device=self.device), face_mask], dim=1
        )
        # CLS row and column of the topology padded with 0, as in MM-CAD
        topology: torch.Tensor = F.pad(
            inputs[self.TOPOLOGY_KEY].to(self.device),
            (0, 0, 1, 0, 1, 0),
            value=0,
        )
        attention_bias: torch.Tensor = net.topo_bias_proj(topology).permute(
            0, 3, 1, 2
        )
        for layer in net.layers:
            tokens = layer(tokens, attn_bias=attention_bias, mask=mask)
        embedding: torch.Tensor = net.output_proj(net.final_norm(tokens)[:, 0])
        return F.normalize(self.head(embedding), dim=-1)
