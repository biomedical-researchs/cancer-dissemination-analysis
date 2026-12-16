"""Pure domain service for Metric 4: Tumor-Vessel Contact Ratio.

Why this metric exists:
    When a tumor recruits blood vessels, new sprouts grow up to the tumor edge
    and wrap around or enter the tumor mass. Measuring what fraction of the
    tumor sits directly on or next to a blood vessel shows how strongly the
    vascular network interacts with the cancer cells.

    We expand the ROI vessel mask by a small contact margin (default 2 pixels)
    and intersect it with the ROI tumor mask. Dividing that overlap by the ROI
    tumor area gives the exact fraction of the tumor in contact with vessels,
    which is always guaranteed to stay between 0.0 and 1.0.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

from src.modules.angiogenesis.domain.models import TumorContactResult


class TumorVesselContactCalculator:
    """Compute `Area(Tumor_ROI & dilate(Vessel_ROI, margin)) / Area(Tumor_ROI)`."""

    @staticmethod
    def _dilate_with_circle(mask: np.ndarray, radius_px: int) -> np.ndarray:
        """Expand a 2D boolean mask with a circular structuring element."""
        if radius_px <= 0 or not np.any(mask):
            return mask.astype(bool, copy=True)

        yy, xx = np.ogrid[-radius_px : radius_px + 1, -radius_px : radius_px + 1]
        circle_element = (xx * xx + yy * yy) <= (radius_px * radius_px)
        return ndimage.binary_dilation(mask, structure=circle_element).astype(bool)

    def calculate(
        self,
        vessel_roi_mask: np.ndarray,
        tumor_roi_mask: np.ndarray | None,
        contact_margin_px: int = 2,
        roi_mask: np.ndarray | None = None,
    ) -> TumorContactResult:
        """Compute Metric 4 safely for both tumor-bearing and healthy fish.

        Cases:
            1. `tumor_roi_mask is None` (healthy control fish without tumor channel):
               Returns `contact_ratio=None` with no warning.
            2. `Area(Tumor_ROI) == 0` (tumor channel given, but zero tumor pixels in ROI):
               Returns `contact_ratio=None` and a clear quality warning instead of
               dividing by zero.
            3. `Area(Tumor_ROI) > 0`:
               Computes `Area(Tumor_ROI & dilate(Vessel_ROI, contact_margin_px)) / Area(Tumor_ROI)`,
               guaranteed to stay in `[0.0, 1.0]`.
        """
        if contact_margin_px < 0:
            raise ValueError(
                f"contact_margin_px must be >= 0, got {contact_margin_px}."
            )

        vessels = np.asarray(vessel_roi_mask, dtype=bool)
        if vessels.ndim != 2 or vessels.size == 0:
            raise ValueError("vessel_roi_mask must be a non-empty 2D boolean array.")

        # Case 1: Healthy control fish (no tumor channel provided).
        if tumor_roi_mask is None:
            return TumorContactResult(
                contact_ratio=None,
                tumor_roi_area_px=0,
                contact_vessel_area_px=0,
                contact_zone_mask=None,
                overlap_mask=None,
                warning=None,
            )

        tumor = np.asarray(tumor_roi_mask, dtype=bool)
        if tumor.shape != vessels.shape:
            raise ValueError(
                f"tumor_roi_mask shape {tumor.shape} must match vessel_roi_mask shape {vessels.shape}."
            )

        if roi_mask is not None:
            roi = np.asarray(roi_mask, dtype=bool)
            if roi.shape != vessels.shape:
                raise ValueError(
                    f"roi_mask shape {roi.shape} must match vessel_roi_mask shape {vessels.shape}."
                )
            vessels = np.logical_and(vessels, roi)
            tumor = np.logical_and(tumor, roi)

        tumor_area_px = int(np.count_nonzero(tumor))

        # Case 2: Tumor channel exists, but zero tumor pixels were detected in the ROI.
        if tumor_area_px == 0:
            empty = np.zeros_like(vessels, dtype=bool)
            return TumorContactResult(
                contact_ratio=None,
                tumor_roi_area_px=0,
                contact_vessel_area_px=0,
                contact_zone_mask=empty,
                overlap_mask=empty,
                warning=(
                    "Tumor channel was provided, but tumor area inside the angiogenesis "
                    "ROI is 0 pixels. Set tumor_vessel_contact_ratio to None to avoid "
                    "division by zero."
                ),
            )

        # Case 3: Valid tumor inside ROI.
        contact_zone = self._dilate_with_circle(vessels, contact_margin_px)
        if roi_mask is not None:
            contact_zone = np.logical_and(contact_zone, roi)

        overlap = np.logical_and(tumor, contact_zone)
        contact_vessel_area_px = int(np.count_nonzero(overlap))
        ratio = float(contact_vessel_area_px) / float(tumor_area_px)

        return TumorContactResult(
            contact_ratio=ratio,
            tumor_roi_area_px=tumor_area_px,
            contact_vessel_area_px=contact_vessel_area_px,
            contact_zone_mask=contact_zone,
            overlap_mask=overlap,
            warning=None,
        )
