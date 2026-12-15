"""Configurable parameters of red-fluorescence detection and dissemination quantification."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, Optional

from src.modules.dissemination.domain.entities.dissemination_error import DisseminationError


@dataclass(frozen=True)
class FluorescenceDetectionSettings:
    """All free parameters; the defaults are reasonable starting points, not validated values.

    background:
        "outside_body_median"  subtract one constant, the median intensity outside the larva (default)
        "tophat"               subtract a grey opening with a (2r+1) square: removes structures wider
                               than ~2r px, so large tumour masses are partly removed as well
        "gaussian"             subtract a Gaussian-blurred copy (sigma = background_radius_px)
        "none"                 use the raw intensities
    threshold:
        "robust"  median + threshold_k x MAD (scaled to sigma) of the larva's pixels (default)
        "otsu"    Otsu's threshold of the larva's pixels
        "fixed"   fixed_threshold, in background-subtracted intensity units
    The threshold is never lower than min_threshold.
    Morphological filtering: binary opening with a (2 opening_radius_px + 1) square (0 = off;
    rectangles at least that wide are preserved exactly), then removal of 8-connected objects
    smaller than min_object_px. Distances and areas are in pixels unless pixel_size_um is set.
    """

    channel: str = "red"
    background: str = "outside_body_median"
    background_radius_px: int = 25
    threshold: str = "robust"
    threshold_k: float = 5.0
    fixed_threshold: float = 0.0
    min_threshold: float = 0.0
    opening_radius_px: int = 0
    min_object_px: int = 5
    heatmap_sigma_px: float = 8.0
    pixel_size_um: Optional[float] = None

    BACKGROUNDS = ("outside_body_median", "tophat", "gaussian", "none")
    THRESHOLDS = ("robust", "otsu", "fixed")
    CHANNELS = ("red", "green", "blue", "gray")

    def __post_init__(self) -> None:
        problems = []
        if self.background not in self.BACKGROUNDS:
            problems.append(f"background must be one of {self.BACKGROUNDS}")
        if self.threshold not in self.THRESHOLDS:
            problems.append(f"threshold must be one of {self.THRESHOLDS}")
        if self.channel not in self.CHANNELS:
            problems.append(f"channel must be one of {self.CHANNELS}")
        if self.background_radius_px < 1 or self.opening_radius_px < 0 or self.min_object_px < 1:
            problems.append("background_radius_px >= 1, opening_radius_px >= 0 and min_object_px >= 1 are required")
        if self.threshold_k <= 0 or self.heatmap_sigma_px <= 0:
            problems.append("threshold_k and heatmap_sigma_px must be > 0")
        if self.pixel_size_um is not None and self.pixel_size_um <= 0:
            problems.append("pixel_size_um must be > 0 when set")
        if problems:
            raise DisseminationError("invalid fluorescence settings: " + "; ".join(problems))

    def as_dict(self) -> Dict[str, object]:
        return asdict(self)
