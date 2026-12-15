"""Interface for segmenting zebrafish body and yolk sac from brightfield."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

from src.modules.angiogenesis.domain.models import AnatomyMask

if TYPE_CHECKING:
    import numpy as np


class AnatomySegmenterInterface(ABC):
    """Contract for turning a 2D brightfield image into body and yolk masks."""

    @abstractmethod
    def segment(self, brightfield: np.ndarray) -> AnatomyMask:
        """Return `AnatomyMask(body_mask, yolk_mask)` at native image size."""
