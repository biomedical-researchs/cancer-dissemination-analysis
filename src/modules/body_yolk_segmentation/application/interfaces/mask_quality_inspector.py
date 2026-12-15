"""Port: quality-control flags for one segmentation result."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, List

from src.modules.body_yolk_segmentation.application.dtos.segmentation_result import SegmentationResult
from src.shared.contracts.quality_warning import QualityWarning


class IMaskQualityInspector(ABC):
    """Inspects masks and returns warnings. It must not modify the masks."""

    needs_probabilities: bool = False

    @abstractmethod
    def inspect(self, image: Any, result: SegmentationResult) -> List[QualityWarning]:
        """Warnings for ``result`` of ``image`` (empty list = nothing flagged)."""
