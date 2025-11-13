from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
from torch import nn

from .classifier import ClassificationHead, ClassificationHeadConfig
from .embedding import PatchEmbedding, PatchEmbeddingConfig
from .encoder import (
    EncoderLayerConfig,
    EncoderStack,
    EncoderStackConfig,
    FeedForwardConfig,
    MultiHeadAttentionConfig,
)
from .patchify import Patchify, PatchifyConfig
from .positional import SinCosPositionalEncoding


@dataclass
class DeepfakeViTConfig:
    """Aggregated configuration describing the deepfake Vision Transformer architecture."""

    patchify: PatchifyConfig
    embedding: PatchEmbeddingConfig
    attention: MultiHeadAttentionConfig
    feedforward: FeedForwardConfig
    num_layers: int = 6
    classifier: ClassificationHeadConfig = ClassificationHeadConfig(d_model=512, dropout=0.1)
    positional_max_len: int = 10000
    use_cls_token: bool = True

    def __post_init__(self) -> None:
        if self.embedding.d_model != self.attention.d_model:
            raise ValueError("Embedding d_model must match attention d_model.")
        if self.embedding.d_model != self.feedforward.d_model:
            raise ValueError("Embedding d_model must match feedforward d_model.")
        if self.classifier.d_model != self.embedding.d_model:
            raise ValueError("Classifier d_model must match embedding d_model.")
        if self.classifier.pooling == "cls" and not self.use_cls_token:
            raise ValueError("CLS pooling requires use_cls_token=True.")


class DeepfakeViT(nn.Module):
    """
    Vision Transformer composed of modular components for deepfake detection.
    """

    def __init__(self, config: DeepfakeViTConfig) -> None:
        """
        Args:
            config: Complete set of hyperparameters aligned with the HLD defaults
                (patch_size=16, d_model=512, num_heads=8, num_layers=6, d_ff=2048).
        """
        super().__init__()
        self.config = config

        self.patchify = Patchify(config.patchify)
        self.embedding = PatchEmbedding(config.embedding)

        self.cls_token = nn.Parameter(
            torch.zeros(1, 1, config.embedding.d_model)
        ) if config.use_cls_token else None
        self.positional_encoding = SinCosPositionalEncoding(
            config.embedding.d_model,
            max_len=config.positional_max_len,
        )
        # TODO: allow switching to learnable positional embeddings if leaderboard dictates.

        encoder_layer_config = EncoderLayerConfig(
            attention=config.attention,
            feedforward=config.feedforward,
            dropout=config.feedforward.dropout,
        )
        self.encoder = EncoderStack(
            EncoderStackConfig(
                layer=encoder_layer_config,
                num_layers=config.num_layers,
            )
        )
        self.classifier = ClassificationHead(config.classifier)
        self.sigmoid = nn.Sigmoid()
        self._reset_parameters()

    def forward(
        self,
        images: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Run the end-to-end deepfake classifier.

        Args:
            images: Tensor shaped (batch, 3, 224, 224) representing RGB frames.
            mask: Optional attention mask aligned with the patch sequence.

        Returns:
            Tensor shaped (batch,) with probabilities (sigmoid outputs) of being deepfake.
        """
        patches, _ = self.patchify(images)
        tokens = self.embedding(patches)

        if self.cls_token is not None:
            cls_tokens = self.cls_token.expand(tokens.size(0), -1, -1)
            tokens = torch.cat([cls_tokens, tokens], dim=1)
            if mask is not None:
                cls_mask = torch.ones(
                    (mask.size(0), mask.size(1), 1),
                    dtype=mask.dtype,
                    device=mask.device,
                )
                mask = torch.cat([cls_mask, mask], dim=-1)

        tokens = self.positional_encoding(tokens)
        encoded = self.encoder(tokens, mask=mask)
        logits = self.classifier(encoded)
        return self.sigmoid(logits)

    def _reset_parameters(self) -> None:
        """Initialize learnable parameters (currently only the CLS token)."""
        nn.init.trunc_normal_(self.cls_token, std=0.02) if self.cls_token is not None else None

    def predict_proba(
        self,
        images: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Convenience wrapper used during inference to obtain deepfake probabilities.

        Args:
            images: Tensor shaped (batch, 3, 224, 224)
            mask: Optional attention mask

        Returns:
            Tensor shaped (batch,) with probabilities in [0, 1]
        """
        self.eval()
        with torch.no_grad():
            return self.forward(images, mask=mask)

