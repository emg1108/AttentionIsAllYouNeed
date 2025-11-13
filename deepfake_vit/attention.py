from __future__ import annotations

"""
Compatibility shim: re-export attention components from encoder module.
"""

from .encoder import MultiHeadAttentionConfig, MultiHeadSelfAttention

__all__ = ["MultiHeadAttentionConfig", "MultiHeadSelfAttention"]

