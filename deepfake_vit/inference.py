from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Sequence

import torch

from .model import DeepfakeViT, DeepfakeViTConfig
from .utils import load_image


@dataclass
class InferenceBatch:
    """Container bundling image tensors with their source paths."""

    paths: List[Path]
    tensor: torch.Tensor


class DeepfakeViTInference:
    """
    High-level helper that loads DeepfakeViT, applies preprocessing, and produces probabilities.
    """

    def __init__(
        self,
        model: DeepfakeViT,
        device: torch.device,
        image_size: tuple[int, int] = (224, 224),
    ) -> None:
        """
        Args:
            model: Initialized DeepfakeViT instance.
            device: torch.device for inference (cpu/cuda).
            image_size: Target size for incoming frames.
        """
        self.model = model.to(device)
        self.device = device
        self.image_size = image_size

    @classmethod
    def from_checkpoint(
        cls,
        config: DeepfakeViTConfig,
        checkpoint_path: Path,
        device: torch.device,
        strict: bool = True,
    ) -> "DeepfakeViTInference":
        """
        Instantiate the inference helper by loading model weights from a checkpoint.

        Args:
            config: Model architecture configuration.
            checkpoint_path: Path to a torch checkpoint file.
            device: Device to place the model on.
            strict: Whether to enforce exact key matching when loading weights.
        """
        model = DeepfakeViT(config)
        state_dict = torch.load(checkpoint_path, map_location=device)
        if isinstance(state_dict, dict) and "state_dict" in state_dict:
            state_dict = state_dict["state_dict"]
        model.load_state_dict(state_dict, strict=strict)
        return cls(model=model, device=device)

    def _to_batches(self, image_paths: Sequence[Path], batch_size: int) -> Iterable[InferenceBatch]:
        """
        Yield batches of preprocessed images.
        """
        batch_paths: List[Path] = []
        tensors: List[torch.Tensor] = []

        for path in image_paths:
            tensor = load_image(path, image_size=self.image_size)
            batch_paths.append(path)
            tensors.append(tensor)

            if len(tensors) == batch_size:
                batch_tensor = torch.stack(tensors).to(self.device)
                yield InferenceBatch(paths=batch_paths.copy(), tensor=batch_tensor)
                batch_paths.clear()
                tensors.clear()

        if tensors:
            batch_tensor = torch.stack(tensors).to(self.device)
            yield InferenceBatch(paths=batch_paths, tensor=batch_tensor)

    def predict_paths(
        self,
        image_paths: Sequence[Path],
        batch_size: int = 16,
    ) -> List[float]:
        """
        Run inference on a sequence of image paths and return probabilities.
        """
        probabilities: List[float] = []
        self.model.eval()
        with torch.no_grad():
            for batch in self._to_batches(image_paths, batch_size=batch_size):
                outputs = self.model.predict_proba(batch.tensor)
                probabilities.extend(outputs.cpu().tolist())
        return probabilities


def write_submission_csv(output_path: Path, identifiers: Sequence[str], probabilities: Sequence[float]) -> None:
    """
    Write competition-ready submission file in CSV format with probability outputs.

    Args:
        output_path: Destination path for the CSV file.
        identifiers: Sequence of sample identifiers matching competition requirements.
        probabilities: Sequence of predicted deepfake probabilities in [0, 1].
    """
    if len(identifiers) != len(probabilities):
        raise ValueError("identifiers and probabilities must be the same length.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(["id", "probability"])
        for sample_id, prob in zip(identifiers, probabilities):
            writer.writerow([sample_id, f"{prob:.6f}"])

