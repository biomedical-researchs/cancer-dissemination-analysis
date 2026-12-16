"""Interface for segmenting fluorescent blood vessels inside the whole fish."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np


class VesselSegmenterInterface(ABC):
    """Contract for detecting blood vessels strictly inside `whole_fish_mask`."""

    @abstractmethod
    def segment(
        self,
        vasculature: np.ndarray,
        whole_fish_mask: np.ndarray,
    ) -> np.ndarray:
        """Return a 2D boolean mask of vessels inside `whole_fish_mask`."""
