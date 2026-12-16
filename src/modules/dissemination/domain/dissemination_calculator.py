"""Pure domain service for the four locked dissemination metrics.

Inputs:
    - `tumor_mask`: red tumor pixels anywhere inside the fish.
    - `primary_zone`: from `PrimaryZoneExpander`.

How the pixels are split:
    - primary tumor   = tumor & primary_zone
    - disseminated    = tumor & ~primary_zone, kept only as 8-connected foci
                        of at least `min_focus_px` pixels

Metrics:
    1. Disseminated cell count: number of those foci.
    2. Dissemination status: "disseminated" when count >= `cell_threshold`
       (default 10, the rule used in the paper), else "not_disseminated".
    3. Disseminated area and its ratio to the primary tumor area.
       Ratio is None (with a warning) when the primary tumor is 0 px.
    4. Mean and max Euclidean distance from the injection center (the primary
       tumor centroid) to each focus centroid. If the primary tumor is 0 px,
       the primary zone centroid is used instead and a warning is added.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import ndimage

from src.modules.dissemination.domain.models import (
    DISSEMINATED,
    NOT_DISSEMINATED,
    DisseminatedFocus,
    DisseminationMetrics,
    DisseminationResult,
    PrimaryZone,
)

EIGHT_CONNECTED = np.ones((3, 3), dtype=bool)


class DisseminationCalculator:
    """Split tumor pixels into primary and disseminated, then measure them."""

    def calculate(
        self,
        tumor_mask: np.ndarray,
        primary_zone: PrimaryZone,
        min_focus_px: int = 4,
        cell_threshold: int = 10,
        pixel_size_um: float | None = None,
    ) -> DisseminationResult:
        if min_focus_px < 1:
            raise ValueError("min_focus_px must be >= 1.")
        if cell_threshold < 1:
            raise ValueError("cell_threshold must be >= 1.")
        if pixel_size_um is not None and pixel_size_um <= 0:
            raise ValueError("pixel_size_um must be > 0 when provided.")

        tumor = np.asarray(tumor_mask, dtype=bool)
        zone = primary_zone.mask
        if tumor.ndim != 2 or tumor.shape != zone.shape:
            raise ValueError(
                f"tumor_mask shape {tumor.shape} must match primary zone shape {zone.shape}."
            )

        warnings: list[str] = []
        primary = tumor & zone
        outside = tumor & ~zone

        # Disseminated foci: 8-connected components outside the zone, >= min_focus_px.
        labels, n = ndimage.label(outside, structure=EIGHT_CONNECTED)
        disseminated = np.zeros_like(outside)
        kept: list[tuple[int, int, tuple[float, float]]] = []
        if n:
            sizes = np.bincount(labels.ravel())
            centroids = ndimage.center_of_mass(outside, labels, index=range(1, n + 1))
            for lab in range(1, n + 1):
                if sizes[lab] >= min_focus_px:
                    kept.append((lab, int(sizes[lab]), (float(centroids[lab - 1][0]), float(centroids[lab - 1][1]))))
            if kept:
                disseminated = np.isin(labels, [k[0] for k in kept])

        primary_area = int(np.count_nonzero(primary))
        dissem_area = int(np.count_nonzero(disseminated))

        # Injection center.
        if primary_area > 0:
            cy, cx = ndimage.center_of_mass(primary)
            center: tuple[float, float] | None = (float(cy), float(cx))
            center_source = "primary_tumor_centroid"
        elif np.any(zone):
            cy, cx = ndimage.center_of_mass(zone)
            center = (float(cy), float(cx))
            center_source = "primary_zone_centroid"
            warnings.append(
                "No tumor pixels inside the primary zone; distances use the primary zone centroid."
            )
        else:
            center = None
            center_source = "none"

        foci = tuple(
            DisseminatedFocus(
                label=i + 1,
                area_px=area,
                centroid_rc=cent,
                distance_px=(math.hypot(cent[0] - center[0], cent[1] - center[1]) if center else 0.0),
            )
            for i, (_, area, cent) in enumerate(kept)
        )

        ratio: float | None
        if primary_area == 0:
            ratio = None
            warnings.append("Primary tumor area is 0 px; disseminated-to-primary ratio is undefined.")
        else:
            ratio = dissem_area / primary_area

        if foci and center is not None:
            dists = [f.distance_px for f in foci]
            mean_px: float | None = float(sum(dists) / len(dists))
            max_px: float | None = float(max(dists))
        elif foci:
            mean_px = max_px = None
            warnings.append("No primary zone; dissemination distances cannot be measured.")
        else:
            mean_px = max_px = None

        count = len(foci)
        has = count >= cell_threshold
        um = pixel_size_um
        metrics = DisseminationMetrics(
            disseminated_cell_count=count,
            has_dissemination=has,
            dissemination_status=DISSEMINATED if has else NOT_DISSEMINATED,
            disseminated_area_px=dissem_area,
            disseminated_area_um2=dissem_area * um * um if um else None,
            primary_tumor_area_px=primary_area,
            disseminated_to_primary_ratio=ratio,
            mean_dissemination_distance_px=mean_px,
            max_dissemination_distance_px=max_px,
            mean_dissemination_distance_um=mean_px * um if (um and mean_px is not None) else None,
            max_dissemination_distance_um=max_px * um if (um and max_px is not None) else None,
        )
        return DisseminationResult(
            metrics=metrics,
            primary_tumor_mask=primary,
            disseminated_mask=disseminated,
            foci=foci,
            injection_center_rc=center,
            injection_center_source=center_source,
            warnings=tuple(warnings),
        )
