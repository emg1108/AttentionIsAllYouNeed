"""
Vision Transformer components for deepfake detection.

The package follows the architecture outlined in the project HLD/LLD:
- patchify inputs into sequences
- embed patches and add positional encoding
- process with a Transformer encoder stack
- pool sequence representations for binary classification
"""

from .model import DeepfakeViT
from .inference import DeepfakeViTInference, write_submission_csv

__all__ = ["DeepfakeViT", "DeepfakeViTInference", "write_submission_csv"]

