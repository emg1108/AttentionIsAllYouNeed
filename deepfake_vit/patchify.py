from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import torch
import torch.nn.functional as F


@dataclass
class PatchifyConfig:
    """Configuration container for patch extraction (default 16×16 patches per HLD)."""

    patch_size: int = 16
    padding: bool = False
    pad_value: float = 0.0


class Patchify:
    """
    Split an image tensor into non-overlapping flattened patches.

    Input:
        images: torch.Tensor shaped (batch, channels, height, width)

    Returns:
        patches: torch.Tensor shaped (batch, num_patches, channels * patch_size * patch_size)
        spatial_shape: tuple containing (num_patches_height, num_patches_width)
    """

    def __init__(self, config: PatchifyConfig) -> None:
        """
        Args:
            config: Patch extraction hyperparameters (e.g., 16×16 patches per HLD).
        """
        self.config = config
        # TODO: expose stride/overlap options for advanced augmentation scenarios.

    def __call__(self, images: torch.Tensor) -> Tuple[torch.Tensor, Tuple[int, int]]:
        """
        Slice the incoming image batch into flattened patches.

        Args:
            images: Tensor of shape (batch, channels, height, width), e.g. (8, 3, 224, 224)

        Returns:
            Tuple containing:
                patches: Tensor shaped (batch, num_patches, channels * patch_size * patch_size),
                    e.g. (8, 196, 768) for 16×16 patches.
                spatial_shape: Tuple with (num_patches_height, num_patches_width),
                    e.g. (14, 14) for 224×224 inputs.
        """
        if images.dim() != 4:
            raise ValueError(f"Expected image tensor with 4 dims, got {images.shape}")

        batch, channels, height, width = images.shape
        patch_size = self.config.patch_size

        if self.config.padding:
            pad_h = (patch_size - height % patch_size) % patch_size
            pad_w = (patch_size - width % patch_size) % patch_size
            if pad_h > 0 or pad_w > 0:
                images = F.pad(
                    images,
                    (0, pad_w, 0, pad_h),
                    mode="constant",
                    value=self.config.pad_value,
                )
                height, width = images.shape[2:]

        if height % patch_size != 0 or width % patch_size != 0:
            raise ValueError("Image dimensions must be divisible by patch_size.")

        num_patches_h = height // patch_size
        num_patches_w = width // patch_size
        num_patches = num_patches_h * num_patches_w
        patch_dim = channels * patch_size * patch_size

        # Unfold height/width dimensions into non-overlapping patch windows.
        patches = images.unfold(2, patch_size, patch_size).unfold(3, patch_size, patch_size)
        patches = patches.contiguous().view(batch, channels, num_patches, patch_size, patch_size)
        # Reorder to (batch, num_patches, flattened_patch_dim) to feed the embedding layer.
        patches = patches.permute(0, 2, 1, 3, 4).contiguous().view(batch, num_patches, patch_dim)

        spatial_shape = (num_patches_h, num_patches_w)
        return patches, spatial_shape

