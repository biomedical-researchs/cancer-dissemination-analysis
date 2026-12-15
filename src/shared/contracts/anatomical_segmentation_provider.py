"""Port through which a consumer module obtains anatomical masks without importing the producer."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from src.shared.contracts.anatomical_segmentation import AnatomicalSegmentation
from src.shared.contracts.model_provenance import ModelProvenance


class IAnatomicalSegmentationProvider(ABC):
    """Segments lateral brightfield larva images into whole body, yolk sac and body excluding yolk.

    Implementations reject inputs outside their validated domain with
    ``src.shared.exceptions.InvalidImageError``; they never resize or crop.
    """

    @property
    @abstractmethod
    def provenance(self) -> ModelProvenance:
        """The verified model behind this provider."""

    @abstractmethod
    def segment_file(self, path: str) -> AnatomicalSegmentation:
        """Read one image file and return its masks at the file's resolution."""

    @abstractmethod
    def segment_array(self, image: Any, source: str = "<array>") -> AnatomicalSegmentation:
        """Segment an image that is already in memory (a NumPy array)."""
