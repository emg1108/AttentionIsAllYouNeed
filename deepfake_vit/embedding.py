from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass
class PatchEmbeddingConfig:
    """Configuration describing the flattened patch dimensionality and ViT hidden size."""

    patch_dim: int
    d_model: int
    dropout: float = 0.0


class PatchEmbedding(nn.Module):
    """
    Linear projection from flattened patch vectors into model dimension.

    Args:
        config: defines input/output dimensions and dropout rate.

    Input:
        patches: torch.Tensor shaped (batch, num_patches, patch_dim)

    Returns:
        torch.Tensor shaped (batch, num_patches, d_model)
    """

    def __init__(self, config: PatchEmbeddingConfig) -> None:
        """
        Args:
            config: Input/hidden dimensionality aligned with the HLD defaults (patch_dim=3*16*16, d_model=512).
        """
        super().__init__()
        self.config = config
        self.projection = nn.Linear(config.patch_dim, config.d_model)
        self.dropout = nn.Dropout(config.dropout) if config.dropout > 0 else nn.Identity()
        # TODO: consider parameter initialization aligned with competition baselines.

    def forward(self, patches: torch.Tensor) -> torch.Tensor:
        """
        Project flattened patches into the Transformer model dimension.

        Args:
            patches: Tensor shaped (batch, num_patches, patch_dim), e.g. (8, 196, 768)

        Returns:
            Tensor shaped (batch, num_patches, d_model), e.g. (8, 196, 512)
        """
        embeddings: torch.Tensor = self.projection(patches)
        # Dropout helps regularize before attention layers during competition training.
        return self.dropout(embeddings)

