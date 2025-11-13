from __future__ import annotations

import torch

from deepfake_vit.embedding import PatchEmbedding, PatchEmbeddingConfig


def test_patch_embedding_projects_to_model_dim() -> None:
    """Check that the projection maps flattened patches into the target model dimension."""
    config = PatchEmbeddingConfig(patch_dim=768, d_model=512, dropout=0.0)
    layer = PatchEmbedding(config)

    patches = torch.randn(4, 10, 768)
    embedded = layer(patches)

    assert embedded.shape == (4, 10, 512)
    assert torch.isfinite(embedded).all()

