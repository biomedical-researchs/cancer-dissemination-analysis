"""Port for a trained body / yolk-sac segmenter."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from src.modules.body_yolk_segmentation.application.dtos.segmentation_result import SegmentationResult


class IBodyYolkSegmenter(ABC):
    """Segments one grayscale brightfield larva image."""

    @abstractmethod
    def segment(self, image: Any, return_probabilities: bool = False) -> SegmentationResult:
        """Return the 3-class map, whole-body mask and yolk mask at the input resolution.

        ``image`` is a 2-D uint8 grayscale array (H, W) or an RGB uint8 array (H, W, 3),
        which is converted with the same ITU-R BT.601 luma transform used for training.
        """
