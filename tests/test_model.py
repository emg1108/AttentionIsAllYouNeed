from __future__ import annotations

import torch

from deepfake_vit.classifier import ClassificationHeadConfig
from deepfake_vit.embedding import PatchEmbeddingConfig
from deepfake_vit.encoder import FeedForwardConfig, MultiHeadAttentionConfig
from deepfake_vit.model import DeepfakeViT, DeepfakeViTConfig
from deepfake_vit.patchify import PatchifyConfig


def _build_model() -> DeepfakeViT:
    """Construct a lightweight DeepfakeViT instance for unit testing."""
    patch_size = 16
    channels = 3
    patch_dim = channels * patch_size * patch_size
    d_model = 128

    config = DeepfakeViTConfig(
        patchify=PatchifyConfig(patch_size=patch_size, padding=False),
        embedding=PatchEmbeddingConfig(patch_dim=patch_dim, d_model=d_model, dropout=0.0),
        attention=MultiHeadAttentionConfig(d_model=d_model, num_heads=4, dropout=0.0),
        feedforward=FeedForwardConfig(d_model=d_model, d_ff=512, dropout=0.0),
        num_layers=2,
        classifier=ClassificationHeadConfig(d_model=d_model, dropout=0.0, pooling="cls"),
        positional_max_len=500,
        use_cls_token=True,
    )
    return DeepfakeViT(config)


def test_model_forward_produces_probabilities() -> None:
    """Full model forward pass should yield sigmoid probabilities in [0, 1]."""
    model = _build_model()
    images = torch.randn(3, 3, 32, 32)

    outputs = model(images)

    assert outputs.shape == (3,)
    assert torch.all(outputs >= 0.0)
    assert torch.all(outputs <= 1.0)

