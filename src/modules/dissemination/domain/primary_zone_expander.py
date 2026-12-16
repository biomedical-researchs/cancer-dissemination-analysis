"""Pure domain service that builds the primary tumor zone from the yolk mask.

Why this step exists:
    Cancer cells are injected into or right next to the yolk sac. The primary
    tumor often bulges a little past the yolk border. If we used the strict
    yolk outline, that bulge would be counted as metastasis. So we grow the
    yolk outward by a size-adaptive margin (15% of the yolk's equivalent circle
    radius) and clip it to the fish. Red foci outside this zone are counted as
    disseminated.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import ndimage

from src.modules.dissemination.domain.models import PrimaryZone
from src.shared.domain.models import AnatomyMask


def _dilate_with_disk(mask: np.ndarray, radius_px: int) -> np.ndarray:
    """Exact Euclidean disk dilation (distance transform keeps large radii fast)."""
    if radius_px <= 0 or not np.any(mask):
        return mask.astype(bool, copy=True)
    distances = ndimage.distance_transform_edt(~mask)
    return distances <= float(radius_px)


class PrimaryZoneExpander:
    """Build `PrimaryZone = dilate(yolk, r) & whole_fish_mask`."""

    def expand(
        self,
        anatomy: AnatomyMask,
        expansion_ratio: float = 0.15,
        clip_to_body: bool = True,
    ) -> PrimaryZone:
        """Return the primary zone.

        Formula:
            1. R_eq = sqrt(yolk_area_px / pi)
            2. r = max(1, round(R_eq * expansion_ratio)), or 0 when the ratio is 0
            3. zone = dilate(yolk, disk(r)), then `& whole_fish_mask` when clipping
        An empty yolk gives an empty zone.
        """
        if expansion_ratio < 0:
            raise ValueError("expansion_ratio must be >= 0.")

        yolk = anatomy.yolk_mask
        yolk_area = int(np.count_nonzero(yolk))
        r_eq = math.sqrt(yolk_area / math.pi) if yolk_area > 0 else 0.0
        if yolk_area == 0 or expansion_ratio == 0:
            radius = 0
        else:
            radius = max(1, int(round(r_eq * expansion_ratio)))

        zone = _dilate_with_disk(yolk, radius)
        if clip_to_body:
            zone = zone & anatomy.whole_fish_mask

        return PrimaryZone(
            mask=zone,
            yolk_area_px=yolk_area,
            equivalent_yolk_radius_px=float(r_eq),
            dilation_radius_px=int(radius),
            expansion_ratio=float(expansion_ratio),
            clipped_to_body=bool(clip_to_body),
        )
