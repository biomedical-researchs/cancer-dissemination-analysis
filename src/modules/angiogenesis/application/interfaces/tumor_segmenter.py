"""Interface for segmenting fluorescent tumor cells inside the whole fish."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np


class TumorSegmenterInterface(ABC):
    """Contract for detecting tumor cells strictly inside `whole_fish_mask`."""

    @abstractmethod
    def segment(
        self,
        tumor: np.ndarray,
        whole_fish_mask: np.ndarray,
    ) -> np.ndarray:
        """Return a 2D boolean mask of tumor pixels inside `whole_fish_mask`."""
