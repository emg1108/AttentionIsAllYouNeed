from __future__ import annotations

import torch

from deepfake_vit.encoder import (
    EncoderLayer,
    EncoderLayerConfig,
    EncoderStack,
    EncoderStackConfig,
    FeedForwardConfig,
    MultiHeadAttentionConfig,
)


def _make_encoder_layer_config(d_model: int = 512) -> EncoderLayerConfig:
    """Utility constructing a standard encoder layer configuration for tests."""
    attention_config = MultiHeadAttentionConfig(d_model=d_model, num_heads=8, dropout=0.1)
    feedforward_config = FeedForwardConfig(d_model=d_model, d_ff=2048, dropout=0.1)
    return EncoderLayerConfig(attention=attention_config, feedforward=feedforward_config, dropout=0.1)


def test_encoder_layer_preserves_shape() -> None:
    """The encoder layer should maintain (batch, sequence, d_model) dimensions."""
    config = _make_encoder_layer_config()
    layer = EncoderLayer(config)

    tokens = torch.randn(2, 17, config.attention.d_model)
    output = layer(tokens)

    assert output.shape == tokens.shape


def test_encoder_stack_applies_multiple_layers() -> None:
    """Stacked encoder layers should still output the original shape."""
    config = EncoderStackConfig(layer=_make_encoder_layer_config(), num_layers=3)
    stack = EncoderStack(config)

    tokens = torch.randn(2, 17, config.layer.attention.d_model)
    output = stack(tokens)

    assert output.shape == tokens.shape

