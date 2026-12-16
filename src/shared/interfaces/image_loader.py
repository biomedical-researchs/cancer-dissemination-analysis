"""Interface for loading aligned 2D zebrafish microscope channels."""

from __future__ import annotations

from abc import ABC, abstractmethod

from src.shared.domain.models import MultichannelFishImage
from src.shared.dtos import ImageSourceDTO


class ImageLoaderInterface(ABC):
    """Contract for reading brightfield plus optional vessel and tumor channels."""

    @abstractmethod
    def load(
        self,
        source: ImageSourceDTO,
        pixel_size_um: float | None = None,
    ) -> MultichannelFishImage:
        """Load aligned 2D arrays into a `MultichannelFishImage`."""
