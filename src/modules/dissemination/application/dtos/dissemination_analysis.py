"""Everything produced for one brightfield / fluorescence image pair."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Tuple

from src.modules.dissemination.application.dtos.dissemination_measurement import DisseminationMeasurement
from src.modules.dissemination.application.dtos.fluorescence_detection import FluorescenceDetection
from src.shared.contracts.anatomical_segmentation import AnatomicalSegmentation
from src.shared.contracts.quality_warning import QualityWarning


@dataclass(frozen=True)
class DisseminationAnalysis:
    """Arrays are (H, W) NumPy arrays from the infrastructure layer.

    fluorescence_in_body: detected fluorescence restricted to the whole-body mask
    yolk_fluorescence / disseminated_fluorescence: its parts inside / outside the yolk sac
    distance_to_yolk: float map, Euclidean distance (px) of every pixel to the yolk sac
    """

    brightfield_path: str
    fluorescence_path: str
    fluorescence: Any
    anatomy: AnatomicalSegmentation
    detection: FluorescenceDetection
    fluorescence_in_body: Any
    yolk_fluorescence: Any
    disseminated_fluorescence: Any
    distance_to_yolk: Any
    measurement: DisseminationMeasurement
    warnings: Tuple[QualityWarning, ...] = ()
