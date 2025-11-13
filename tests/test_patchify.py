from __future__ import annotations

import torch

from deepfake_vit.patchify import Patchify, PatchifyConfig
from deepfake_vit.utils import make_dummy_image_batch


def test_patchify_outputs_expected_shapes() -> None:
    """Verify 224x224-compatible inputs produce the expected 16x16 patch layout."""
    config = PatchifyConfig(patch_size=16, padding=False)
    patchify = Patchify(config)

    images = make_dummy_image_batch(batch_size=2, channels=3, height=32, width=32)
    patches, spatial_shape = patchify(images)

    expected_num_patches = (32 // 16) * (32 // 16)
    assert patches.shape == (2, expected_num_patches, 3 * 16 * 16)
    assert spatial_shape == (2, 2)


def test_patchify_padding_expands_image() -> None:
    """Ensure padding mode handles smaller inputs by expanding to full patch grids."""
    config = PatchifyConfig(patch_size=16, padding=True, pad_value=0.0)
    patchify = Patchify(config)

    images = make_dummy_image_batch(batch_size=1, channels=3, height=30, width=28)
    patches, spatial_shape = patchify(images)

    assert spatial_shape == (2, 2)
    assert patches.shape == (1, 4, 3 * 16 * 16)
    assert torch.allclose(patches[:, 3, :], torch.zeros_like(patches[:, 3, :]), atol=1e-6) is False

