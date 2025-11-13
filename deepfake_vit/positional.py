from __future__ import annotations

import math
from typing import Optional

import torch
from torch import nn


class SinCosPositionalEncoding(nn.Module):
    """
    Deterministic sinusoidal positional encoding from the Transformer paper.

    Suitable for sequence lengths up to `max_len`, matching the fixed-length assumptions in the HLD.
    """

    def __init__(self, d_model: int, max_len: int = 10000) -> None:
        """
        Args:
            d_model: Hidden size of the Transformer (e.g., 512).
            max_len: Maximum number of tokens (e.g., 196 patches + 1 CLS for 224x224 inputs).
        """
        super().__init__()
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))

        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        # Buffer keeps positional table on the correct device without tracking gradients.
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor, start_index: int = 0) -> torch.Tensor:
        """
        Add sinusoidal positions to a sequence tensor.

        Args:
            x: Tensor shaped (batch, sequence_length, d_model)
            start_index: Offset for tiled positional encodings (supports chunked inputs)

        Returns:
            Tensor with the same shape as the input, enriched with positional information.
        """
        seq_len = x.size(1)
        end_index = start_index + seq_len
        if end_index > self.pe.size(0):
            raise ValueError("Positional encoding length exceeded. Increase max_len.")
        positional = self.pe[start_index:end_index].unsqueeze(0).to(dtype=x.dtype)
        return x + positional


class LearnablePositionalEncoding(nn.Module):
    """
    Learnable positional embeddings for flexibility with varying patch counts.
    """

    def __init__(self, num_positions: int, d_model: int) -> None:
        """
        Args:
            num_positions: Maximum number of tokens (e.g., 197 for 224x224 images + CLS token).
            d_model: Hidden dimension of the Transformer encoder.
        """
        super().__init__()
        self.embedding = nn.Embedding(num_positions, d_model)

    def forward(self, x: torch.Tensor, positions: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Add learnable positional embeddings to an input sequence.

        Args:
            x: Tensor shaped (batch, sequence_length, d_model)
            positions: Optional indices shaped (batch, sequence_length)

        Returns:
            Tensor shaped (batch, sequence_length, d_model) with positional information added.
        """
        batch, seq_len, _ = x.shape
        if positions is None:
            positions = torch.arange(seq_len, device=x.device).unsqueeze(0).expand(batch, seq_len)
        pos_embedding = self.embedding(positions)
        return x + pos_embedding

