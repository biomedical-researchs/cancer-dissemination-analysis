"""Interface for computing vascular density, length, branching, and sprouts."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

from src.modules.angiogenesis.application.dtos import AnalysisConfigDTO
from src.modules.angiogenesis.domain.models import VesselTopologyResult
from src.shared.domain.models import TumorMask

if TYPE_CHECKING:
    import numpy as np


class VesselMetricEngineInterface(ABC):
    """Contract wrapping the external vessel analysis engine behind Clean Architecture."""

    @abstractmethod
    def compute_metrics(
        self,
        vessel_roi_mask: np.ndarray,
        roi_mask: np.ndarray,
        tumor_mask: TumorMask | None,
        config: AnalysisConfigDTO,
    ) -> VesselTopologyResult:
        """Compute Metrics 1, 2, and 3 inside `roi_mask`."""
