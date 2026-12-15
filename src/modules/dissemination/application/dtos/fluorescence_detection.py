"""Output of red-fluorescence detection on one image."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class FluorescenceDetection:
    """mask: bool (H, W) detected fluorescence over the whole image (not yet limited to the larva);
    signal: float (H, W) background-subtracted intensity; threshold: in the same units;
    background_level: the subtracted constant, or the mean of the subtracted background image;
    saturated_fraction: share of detected pixels at the image's maximum possible value."""

    mask: Any
    signal: Any
    threshold: float
    background_level: float
    saturated_fraction: float
