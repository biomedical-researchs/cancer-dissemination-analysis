"""Thresholds of the quality-control warnings (they flag; they never change a mask)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

from src.modules.body_yolk_segmentation.domain.entities.body_yolk_segmentation_error import (
    BodyYolkSegmentationError,
)


@dataclass(frozen=True)
class MaskQualityThresholds:
    """Deliberately wide, heuristic limits for flagging implausible masks.

    They were NOT calibrated on the training distribution or on the test split:
    they only catch gross failures (no larva, several larvae, implausible yolk
    size, low network confidence). A warning means "look at this image", not
    "the mask is wrong", and no warning does not prove the mask is right.
    """

    min_component_px: int = 50                                   # smaller components count as fragments
    whole_body_area_fraction: Tuple[float, float] = (0.03, 0.60)  # of the image
    yolk_to_whole_body_fraction: Tuple[float, float] = (0.03, 0.45)
    low_confidence_probability: float = 0.6                      # max softmax below this = uncertain pixel
    max_uncertain_foreground_fraction: float = 0.05
    max_rgb_channel_difference: int = 2                          # above this, an RGB input is not gray

    def __post_init__(self) -> None:
        for name in ("whole_body_area_fraction", "yolk_to_whole_body_fraction"):
            lo, hi = getattr(self, name)
            if not 0.0 <= lo < hi <= 1.0:
                raise BodyYolkSegmentationError(f"{name} must satisfy 0 <= low < high <= 1, got {(lo, hi)}")
        if self.min_component_px < 1:
            raise BodyYolkSegmentationError("min_component_px must be >= 1")
        if not 0.0 < self.low_confidence_probability <= 1.0:
            raise BodyYolkSegmentationError("low_confidence_probability must be in (0, 1]")
