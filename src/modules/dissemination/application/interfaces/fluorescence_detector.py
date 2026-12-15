"""Port: detect fluorescent pixels."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from src.modules.dissemination.application.dtos.fluorescence_detection import FluorescenceDetection
from src.modules.dissemination.domain.entities.fluorescence_detection_settings import FluorescenceDetectionSettings


class IFluorescenceDetector(ABC):
    @abstractmethod
    def detect(self, fluorescence: Any, whole_body_mask: Any,
               settings: FluorescenceDetectionSettings) -> FluorescenceDetection:
        """Background subtraction, thresholding and morphological filtering."""
