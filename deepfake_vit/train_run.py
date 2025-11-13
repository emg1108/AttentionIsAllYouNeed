from __future__ import annotations

import argparse
from dataclasses import asdict
from typing import Iterable

import torch
from torch import nn
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset

from .classifier import ClassificationHeadConfig
from .embedding import PatchEmbeddingConfig
from .model import DeepfakeViT, DeepfakeViTConfig
from .patchify import PatchifyConfig
from .utils import compute_metrics, default_collate_fn
from .encoder import FeedForwardConfig, MultiHeadAttentionConfig


def default_config() -> DeepfakeViTConfig:
    """
    Build the default configuration aligned with the competition HLD/LLD.

    Returns:
        DeepfakeViTConfig populated with patch_size=16, d_model=512, num_heads=8, etc.
    """
    patch_size = 16
    channels = 3
    patch_dim = channels * patch_size * patch_size
    d_model = 512
    return DeepfakeViTConfig(
        patchify=PatchifyConfig(patch_size=patch_size, padding=True),
        embedding=PatchEmbeddingConfig(patch_dim=patch_dim, d_model=d_model, dropout=0.1),
        attention=MultiHeadAttentionConfig(d_model=d_model, num_heads=8, dropout=0.1),
        feedforward=FeedForwardConfig(d_model=d_model, d_ff=2048, dropout=0.1),
        num_layers=6,
        classifier=ClassificationHeadConfig(d_model=d_model, dropout=0.1, pooling="cls"),
        positional_max_len=10000,
        use_cls_token=True,
    )


def train(
    model: DeepfakeViT,
    dataloader: Iterable,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    epochs: int,
) -> None:
    """
    Train the DeepfakeViT model for a given number of epochs.

    Args:
        model: The Vision Transformer to optimize.
        dataloader: Iterable yielding (images, labels) where images are shaped (batch, 3, 224, 224).
        optimizer: Optimizer instance (AdamW by default).
        criterion: Loss function (e.g., BCELoss).
        device: Target device for computation.
        epochs: Number of training epochs.
    """
    model.train()
    for epoch in range(epochs):
        running_loss = 0.0
        for images, labels in dataloader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)

        epoch_loss = running_loss / len(dataloader.dataset)
        print(f"Epoch {epoch + 1}/{epochs} - Loss: {epoch_loss:.4f}")


def evaluate(model: DeepfakeViT, dataloader: Iterable, device: torch.device) -> None:
    """
    Evaluate the model and print accuracy metrics.

    Args:
        model: Trained Vision Transformer.
        dataloader: Iterable yielding evaluation batches.
        device: torch.device to run evaluation on.
    """
    model.eval()
    all_preds = []
    all_targets = []
    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(device)
            outputs = model(images)
            all_preds.append(outputs.cpu())
            all_targets.append(labels)

    predictions = torch.cat(all_preds)
    targets = torch.cat(all_targets)
    metrics = compute_metrics(predictions, targets)
    print("Evaluation metrics:", metrics)


def parse_args() -> argparse.Namespace:
    """
    Parse command-line arguments for training configuration overrides.
    """
    parser = argparse.ArgumentParser(description="Train Deepfake ViT model.")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main() -> None:
    """
    Entry point for training: loads config, sets up dummy data, and runs train/eval loops.
    """
    args = parse_args()
    device = torch.device(args.device)

    config = default_config()
    model = DeepfakeViT(config).to(device)
    print("Model configuration:", asdict(config))
    print(model)

    dummy_dataset: Dataset = torch.utils.data.TensorDataset(
        torch.randn(32, 3, 224, 224),
        torch.randint(0, 2, (32,), dtype=torch.float32),
    )
    dataloader = DataLoader(
        dummy_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=default_collate_fn,
    )

    optimizer = AdamW(model.parameters(), lr=args.lr)
    criterion = nn.BCELoss()

    train(model, dataloader, optimizer, criterion, device, epochs=args.epochs)
    evaluate(model, dataloader, device)


if __name__ == "__main__":
    main()

