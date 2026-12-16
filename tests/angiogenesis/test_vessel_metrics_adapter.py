"""Integration unit tests for `VesselMetricsAdapter` wrapping `vessel_metrics`.

We test key scientific guarantees on clean synthetic vessel geometries:
    1. A pre-existing main vessel cut at both ROI borders has its border ends
       excluded (`border_exclusion_px=2`), while a true internal sprout branch
       is counted cleanly.
    2. Tumor-directed sprout counting distinguishes a sprout growing toward a
       tumor mass within both angle and distance limits from a sprout growing
       away or too far from the tumor, and returns `None` in healthy-control mode.
    3. Dense vascular meshes with >255 segments do not overflow uint8 labels.
"""

from __future__ import annotations

import numpy as np

from src.modules.angiogenesis.application.dtos import AnalysisConfigDTO
from src.modules.angiogenesis.domain.models import TumorMask
from src.modules.angiogenesis.infrastructure.metrics.vessel_metrics_adapter import (
    VesselMetricsAdapter,
)


def test_vessel_metrics_adapter_excludes_cut_border_endpoints_and_counts_sprout() -> None:
    """Cut main vessels crossing the ROI boundary must not count as new sprouts."""
    roi = np.zeros((100, 120), dtype=bool)
    roi[20:80, 20:100] = True

    vessels = np.zeros((100, 120), dtype=bool)
    # Main vessel crossing horizontally from ROI left edge (col 20) to right edge (col 99).
    vessels[50, 20:100] = True
    # One new angiogenic sprout growing upward inside the ROI from col 60 to row 30.
    vessels[30:51, 60] = True

    adapter = VesselMetricsAdapter(skeleton_prune_px=3)
    cfg = AnalysisConfigDTO(border_exclusion_px=2)

    result = adapter.compute_metrics(
        vessel_roi_mask=vessels,
        roi_mask=roi,
        tumor_mask=None,
        config=cfg,
    )

    assert result.vessel_density > 0.0
    assert result.total_vessel_length_px >= 95.0
    assert result.branch_point_count == 1
    assert result.sprout_endpoint_count == 1
    assert result.tumor_directed_sprout_count is None


def test_vessel_metrics_adapter_identifies_tumor_directed_sprouts() -> None:
    """Only sprouts pointing toward the tumor within angle and distance limits count."""
    roi = np.zeros((120, 120), dtype=bool)
    roi[10:110, 10:110] = True

    vessels = np.zeros((120, 120), dtype=bool)
    # Main vessel crossing top-to-bottom across the entire ROI so its cut ends are excluded.
    vessels[10:110, 60] = True
    # Rightward sprout growing toward the tumor on the right (col 60 -> col 82 at row 50).
    vessels[50, 60:83] = True
    # Leftward sprout growing away from the tumor (col 60 -> col 38 at row 75).
    vessels[75, 38:61] = True

    raw_tumor = np.zeros((120, 120), dtype=bool)
    raw_tumor[45:56, 90:102] = True
    tumor_mask = TumorMask.from_whole_fish_mask(
        whole_fish_tumor=raw_tumor,
        whole_fish_mask=roi,
        roi_mask=roi,
    )

    adapter = VesselMetricsAdapter(skeleton_prune_px=3)

    within_limit = adapter.compute_metrics(
        vessel_roi_mask=vessels,
        roi_mask=roi,
        tumor_mask=tumor_mask,
        config=AnalysisConfigDTO(
            border_exclusion_px=2,
            tumor_direction_angle_deg=60.0,
            max_tumor_sprout_distance_px=20.0,
        ),
    )
    assert within_limit.sprout_endpoint_count == 2
    assert within_limit.tumor_directed_sprout_count == 1

    # Same sprout (8 px away) must be excluded when max distance is 5 px.
    beyond_limit = adapter.compute_metrics(
        vessel_roi_mask=vessels,
        roi_mask=roi,
        tumor_mask=tumor_mask,
        config=AnalysisConfigDTO(
            border_exclusion_px=2,
            tumor_direction_angle_deg=60.0,
            max_tumor_sprout_distance_px=5.0,
        ),
    )
    assert beyond_limit.sprout_endpoint_count == 2
    assert beyond_limit.tumor_directed_sprout_count == 0


def test_vessel_metrics_adapter_handles_more_than_255_vessel_segments() -> None:
    """Dense vascular meshes with >255 edge segments must not overflow uint8 labels."""
    roi = np.ones((220, 220), dtype=bool)
    vessels = np.zeros((220, 220), dtype=bool)

    # Create a 17x17 vascular grid -> >500 segments between junctions (>255 uint8 max).
    for r in range(20, 195, 11):
        vessels[r, 20:195] = True
    for c in range(20, 195, 11):
        vessels[20:195, c] = True

    adapter = VesselMetricsAdapter(skeleton_prune_px=3)
    result = adapter.compute_metrics(
        vessel_roi_mask=vessels,
        roi_mask=roi,
        tumor_mask=None,
        config=AnalysisConfigDTO(),
    )

    assert result.branch_point_count > 100
    assert result.total_vessel_length_px > 1000.0
