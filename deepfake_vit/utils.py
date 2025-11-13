from __future__ import annotations

from pathlib import Path
from typing import Callable, Dict, Optional, Tuple

import torch
from PIL import Image
from torchvision import transforms


def load_image(path: Path, image_size: Optional[Tuple[int, int]] = None) -> torch.Tensor:
    """
    Load an RGB image from disk and convert it to a tensor with channel-first layout.

    Args:
        path: File path to the image.
        image_size: Optional (height, width) resize target (e.g., (224, 224) for the challenge).

    Returns:
        Tensor shaped (3, H, W) with pixel values in [0, 1].
    """
    img = Image.open(path).convert("RGB")
    transform_list = [transforms.ToTensor()]
    if image_size is not None:
        transform_list.insert(0, transforms.Resize(image_size))
    transform = transforms.Compose(transform_list)
    return transform(img)


def create_attention_mask(sequence_lengths: torch.Tensor, max_len: int) -> torch.Tensor:
    """
    Create a boolean attention mask for variable length sequences.

    Args:
        sequence_lengths: Tensor of shape (batch,) with valid token counts.
        max_len: Maximum sequence length to broadcast across attention scores.

    Returns:
        Tensor shaped (batch, 1, max_len) suitable for use with attention weights.
    """
    batch_size = sequence_lengths.size(0)
    arange = torch.arange(max_len, device=sequence_lengths.device).expand(batch_size, -1)
    mask = arange < sequence_lengths.unsqueeze(1)
    return mask.unsqueeze(1)


def compute_metrics(predictions: torch.Tensor, targets: torch.Tensor) -> Dict[str, float]:
    """
    Compute simple metrics for binary classification.

    Args:
        predictions: Tensor of probabilities shaped (batch,)
        targets: Tensor of binary labels shaped (batch,)

    Returns:
        Dictionary containing the scalar accuracy score.
    """
    preds = (predictions >= 0.5).float()
    accuracy = (preds == targets).float().mean().item()
    return {"accuracy": accuracy}


def default_collate_fn(
    batch: list[Tuple[torch.Tensor, torch.Tensor]],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Collate function for DataLoader to stack image tensors and labels.

    Args:
        batch: List of (image, label) pairs where images are shaped (3, H, W).

    Returns:
        Tuple of:
            images_tensor: Tensor shaped (batch, 3, H, W)
            labels_tensor: Tensor shaped (batch,)
    """
    images, labels = zip(*batch)
    images_tensor = torch.stack(images)
    labels_tensor = torch.tensor(labels, dtype=torch.float32)
    return images_tensor, labels_tensor


def make_dummy_image_batch(
    batch_size: int,
    channels: int,
    height: int,
    width: int,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """
    Utility primarily for tests: generate random image batch tensor.

    Args:
        batch_size: Number of images, e.g., 2.
        channels: Channel count, e.g., 3 for RGB.
        height: Image height such as 224.
        width: Image width such as 224.
        device: Optional torch.device for tensor allocation.

    Returns:
        Tensor shaped (batch_size, channels, height, width) with random values.
    """
    return torch.randn(batch_size, channels, height, width, device=device)

