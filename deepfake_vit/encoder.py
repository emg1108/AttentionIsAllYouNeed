from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
from torch import nn


@dataclass
class MultiHeadAttentionConfig:
    """
    Configuration for multi-head self-attention.
    """

    d_model: int
    num_heads: int
    dropout: float = 0.0

    def __post_init__(self) -> None:
        if self.d_model % self.num_heads != 0:
            raise ValueError("d_model must be divisible by num_heads.")


class MultiHeadSelfAttention(nn.Module):
    """
    Multi-head self-attention following the Attention Is All You Need formulation.

    Input:
        x: torch.Tensor shaped (batch, sequence_length, d_model), e.g. (8, 197, 512)
        mask: optional attention mask shaped (batch, 1, sequence_length) or
            (batch, sequence_length, sequence_length)

    Returns:
        torch.Tensor shaped (batch, sequence_length, d_model) after attention mixing
    """

    def __init__(self, config: MultiHeadAttentionConfig) -> None:
        """
        Args:
            config: Attention configuration (num_heads=8, d_model=512 by default).
        """
        super().__init__()
        self.config = config
        self.head_dim = config.d_model // config.num_heads

        self.qkv_proj = nn.Linear(config.d_model, config.d_model * 3)
        self.out_proj = nn.Linear(config.d_model, config.d_model)
        self.dropout = nn.Dropout(config.dropout)

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Compute scaled dot-product attention across multiple heads.

        Args:
            x: Tensor shaped (batch, sequence_length, d_model)
            mask: Broadcastable mask where 0 entries indicate positions to suppress.

        Returns:
            Tensor shaped (batch, sequence_length, d_model)
        """
        batch_size, seq_len, _ = x.shape
        qkv = self.qkv_proj(x)
        qkv = qkv.view(batch_size, seq_len, 3, self.config.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, batch, heads, seq_len, head_dim)
        query, key, value = qkv.unbind(dim=0)

        scores = torch.matmul(query, key.transpose(-2, -1)) / (self.head_dim**0.5)
        if mask is not None:
            # Masked positions receive -inf so softmax zeroes them out.
            scores = scores.masked_fill(mask == 0, float("-inf"))

        attention = torch.softmax(scores, dim=-1)
        attention = self.dropout(attention)

        context = torch.matmul(attention, value)
        context = context.transpose(1, 2).contiguous().view(batch_size, seq_len, self.config.d_model)

        return self.out_proj(context)


@dataclass
class FeedForwardConfig:
    """Dimensions and dropout rate for the Transformer feed-forward block."""

    d_model: int
    d_ff: int
    dropout: float = 0.0


class FeedForwardNetwork(nn.Module):
    def __init__(self, config: FeedForwardConfig) -> None:
        """
        Args:
            config: Module width settings, typically d_model=512, d_ff=2048 per HLD.
        """
        super().__init__()
        self.config = config
        self.net = nn.Sequential(
            nn.Linear(config.d_model, config.d_ff),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.d_ff, config.d_model),
            nn.Dropout(config.dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Transform tokens with the position-wise MLP.

        Args:
            x: Tensor shaped (batch, sequence_length, d_model)

        Returns:
            Tensor with identical shape containing non-linear transformations.
        """
        return self.net(x)


@dataclass
class EncoderLayerConfig:
    """Bundle attention and feed-forward configs alongside residual dropout."""

    attention: MultiHeadAttentionConfig
    feedforward: FeedForwardConfig
    dropout: float = 0.0


class EncoderLayer(nn.Module):
    def __init__(self, config: EncoderLayerConfig) -> None:
        """
        Args:
            config: Complete specification for a single Transformer encoder layer.
        """
        super().__init__()
        self.config = config

        self.self_attention = MultiHeadSelfAttention(config.attention)
        self.feedforward = FeedForwardNetwork(config.feedforward)

        self.attn_norm = nn.LayerNorm(config.attention.d_model)
        self.ffn_norm = nn.LayerNorm(config.feedforward.d_model)
        self.dropout = nn.Dropout(config.dropout)
        # TODO: integrate stochastic depth or competition-specific regularization.

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Apply pre-norm self-attention and feed-forward transformations.

        Args:
            x: Tensor shaped (batch, sequence_length, d_model)
            mask: Optional attention mask broadcastable to attention scores.

        Returns:
            Tensor with the same shape after attention + feed-forward updates.
        """
        attn_input = self.attn_norm(x)
        attn_output = self.self_attention(attn_input, mask=mask)
        x = x + self.dropout(attn_output)

        ffn_input = self.ffn_norm(x)
        ffn_output = self.feedforward(ffn_input)
        x = x + self.dropout(ffn_output)
        return x


@dataclass
class EncoderStackConfig:
    """Configuration describing how many encoder layers to stack."""

    layer: EncoderLayerConfig
    num_layers: int


class EncoderStack(nn.Module):
    def __init__(self, config: EncoderStackConfig) -> None:
        """
        Args:
            config: Layer template and depth (e.g., 6 layers for the competition baseline).
        """
        super().__init__()
        self.layers = nn.ModuleList([EncoderLayer(config.layer) for _ in range(config.num_layers)])
        self.final_norm = nn.LayerNorm(config.layer.attention.d_model)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Pass tokens sequentially through each encoder layer.

        Args:
            x: Tensor shaped (batch, sequence_length, d_model)
            mask: Optional attention mask shared by every layer.

        Returns:
            Tensor shaped (batch, sequence_length, d_model) post final LayerNorm.
        """
        for layer in self.layers:
            x = layer(x, mask=mask)
        return self.final_norm(x)

