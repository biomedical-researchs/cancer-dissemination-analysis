"""Port: split fluorescence by anatomy and compute the dissemination measurements."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from src.modules.dissemination.application.dtos.dissemination_analysis import DisseminationAnalysis
from src.modules.dissemination.application.dtos.fluorescence_detection import FluorescenceDetection
from src.modules.dissemination.domain.entities.fluorescence_detection_settings import FluorescenceDetectionSettings
from src.shared.contracts.anatomical_segmentation import AnatomicalSegmentation


class IDisseminationQuantifier(ABC):
    @abstractmethod
    def quantify(self, fluorescence: Any, detection: FluorescenceDetection, anatomy: AnatomicalSegmentation,
                 settings: FluorescenceDetectionSettings, brightfield_path: str = "",
                 fluorescence_path: str = "") -> DisseminationAnalysis:
        """Measurements restricted to the whole body; yolk vs disseminated parts."""
