"""Pure domain service that expands the yolk mask into the angiogenesis ROI.

Why this step exists:
    In zebrafish xenograft experiments, cancer cells are often injected in or
    right next to the yolk sac. New blood vessels sprout from the subintestinal
    vein basket just above the yolk and grow across the yolk border.
    If we only looked inside the strict yolk boundary, we would miss the root of
    those sprouts. Expanding the yolk outward by a size-adaptive radius (25% of
    the yolk's equivalent circle radius) captures the whole sprouting zone while
    clipping to the fish body keeps outside background out.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import ndimage

from src.modules.angiogenesis.domain.models import AnalysisRoi
from src.shared.domain.models import AnatomyMask


class YolkRoiExpander:
    """Expand the yolk mask proportionally and clip it to the fish silhouette."""

    @staticmethod
    def _dilate_with_circle(mask: np.ndarray, radius_px: int) -> np.ndarray:
        """Expand a 2D boolean mask with an exact Euclidean disk of radius `radius_px`.

        For small radii we use `binary_dilation` with a circular structuring
        element directly. For larger radii, checking where the exact Euclidean
        distance from the mask is `<= radius_px` gives the exact same pixel-for-pixel
        circular dilation in a few milliseconds.
        """
        if radius_px <= 0 or not np.any(mask):
            return mask.astype(bool, copy=True)

        if radius_px <= 8:
            yy, xx = np.ogrid[-radius_px : radius_px + 1, -radius_px : radius_px + 1]
            circle_element = (xx * xx + yy * yy) <= (radius_px * radius_px)
            return ndimage.binary_dilation(mask, structure=circle_element).astype(bool)

        distances = ndimage.distance_transform_edt(~mask)
        return (distances <= float(radius_px)).astype(bool)

    def expand(
        self,
        anatomy: AnatomyMask,
        yolk_expansion_ratio: float = 0.25,
        clip_roi_to_body: bool = True,
    ) -> AnalysisRoi:
        """Build the angiogenesis `AnalysisRoi` from `AnatomyMask`.

        Formula:
            1. Equivalent yolk radius: R_eq = sqrt(yolk_area_px / pi)
            2. Dilation radius: r = max(1, round(R_eq * yolk_expansion_ratio))
               (when yolk_expansion_ratio == 0, r = 0; when yolk is empty, returns empty ROI)
            3. Expand yolk by circular disk of radius r.
            4. If `clip_roi_to_body` is True, intersect with `whole_fish_mask`.
        """
        if yolk_expansion_ratio < 0.0:
            raise ValueError(
                f"yolk_expansion_ratio must be >= 0, got {yolk_expansion_ratio}."
            )

        yolk_area = anatomy.yolk_area_px
        if yolk_area == 0:
            empty_mask = np.zeros_like(anatomy.yolk_mask, dtype=bool)
            return AnalysisRoi(
                mask=empty_mask,
                yolk_area_px=0,
                equivalent_yolk_radius_px=0.0,
                dilation_radius_px=0,
                expansion_ratio=float(yolk_expansion_ratio),
                clipped_to_body=bool(clip_roi_to_body),
            )

        equiv_radius = math.sqrt(float(yolk_area) / math.pi)
        if yolk_expansion_ratio == 0.0:
            dilation_radius = 0
        else:
            dilation_radius = max(1, int(round(equiv_radius * yolk_expansion_ratio)))

        expanded = self._dilate_with_circle(anatomy.yolk_mask, dilation_radius)
        if clip_roi_to_body:
            expanded = np.logical_and(expanded, anatomy.whole_fish_mask)

        return AnalysisRoi(
            mask=expanded,
            yolk_area_px=yolk_area,
            equivalent_yolk_radius_px=float(equiv_radius),
            dilation_radius_px=int(dilation_radius),
            expansion_ratio=float(yolk_expansion_ratio),
            clipped_to_body=bool(clip_roi_to_body),
        )
