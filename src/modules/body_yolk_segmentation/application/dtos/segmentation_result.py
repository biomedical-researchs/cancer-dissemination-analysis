"""Model 1 inference output at the original image resolution."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict


@dataclass(frozen=True)
class SegmentationResult:
    """Masks for one image, all ``height`` x ``width`` (the input resolution).

    The array fields hold NumPy arrays produced by the infrastructure layer; they
    are typed as ``Any`` so this DTO stays free of third-party imports.

    label_map:        uint8, 0 background / 1 body excluding yolk / 2 yolk
    whole_body_mask:  bool, label_map > 0 (yolk included)
    yolk_mask:        bool, label_map == 2
    probabilities:    optional float32 (3, height, width) softmax output
    """

    label_map: Any
    whole_body_mask: Any
    yolk_mask: Any
    height: int
    width: int
    probabilities: Any = None
    metadata: Dict[str, Any] = field(default_factory=dict)
