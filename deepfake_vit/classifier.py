from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
from torch import nn


PoolingMode = Literal["cls", "avg"]


@dataclass
class ClassificationHeadConfig:
    """Settings for pooling strategy and projection dimension."""

    d_model: int
    dropout: float = 0.1
    pooling: PoolingMode = "cls"


class ClassificationHead(nn.Module):
    """
    Pool Transformer outputs and produce a binary classification logit.
    """

    def __init__(self, config: ClassificationHeadConfig) -> None:
        """
        Args:
            config: Classifier hyperparameters; defaults mirror HLD (dropout=0.1, CLS pooling).
        """
        super().__init__()
        self.config = config
        self.dropout = nn.Dropout(config.dropout)
        self.fc = nn.Linear(config.d_model, 1)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """
        Convert encoded tokens into a single logit.

        Args:
            tokens: Tensor shaped (batch, sequence_length, d_model)

        Returns:
            Tensor shaped (batch,) containing logits prior to sigmoid activation.
        """
        pooled = self._pool(tokens)
        pooled = self.dropout(pooled)
        logits = self.fc(pooled)
        return logits.squeeze(-1)

    def _pool(self, tokens: torch.Tensor) -> torch.Tensor:
        """
        Apply the configured pooling strategy (CLS or average).

        Args:
            tokens: Tensor shaped (batch, sequence_length, d_model)

        Returns:
            Tensor shaped (batch, d_model) with pooled representations.
        """
        if self.config.pooling == "cls":
            return tokens[:, 0]
        if self.config.pooling == "avg":
            return tokens.mean(dim=1)
        raise ValueError(f"Unsupported pooling mode: {self.config.pooling}")

