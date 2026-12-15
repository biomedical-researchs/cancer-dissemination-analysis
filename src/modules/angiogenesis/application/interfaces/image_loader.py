"""Interface for loading aligned 2D zebrafish microscopy channels."""

from __future__ import annotations

from abc import ABC, abstractmethod

from src.modules.angiogenesis.application.dtos import ImageSourceDTO
from src.modules.angiogenesis.domain.models import MultichannelFishImage


class ImageLoaderInterface(ABC):
    """Contract for reading brightfield, vessel, and optional tumor images."""

    @abstractmethod
    def load(
        self,
        source: ImageSourceDTO,
        pixel_size_um: float | None = None,
    ) -> MultichannelFishImage:
        """Load aligned 2D arrays from disk or memory into `MultichannelFishImage`."""
