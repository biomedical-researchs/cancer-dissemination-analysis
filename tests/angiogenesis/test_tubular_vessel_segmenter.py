"""Unit tests for pinhole filling in `TubularVesselSegmenter`."""

from __future__ import annotations

import numpy as np

from src.modules.angiogenesis.application.dtos import AnalysisConfigDTO
from src.modules.angiogenesis.infrastructure.metrics.vessel_metrics_adapter import (
    VesselMetricsAdapter,
)
from src.modules.angiogenesis.infrastructure.segmenters.tubular_vessel_segmenter import (
    TubularVesselSegmenter,
)


def test_fill_small_holes_fills_internal_pinholes_and_preserves_real_loops() -> None:
    """Internal holes `<= max_hole_area_px` are filled; larger loops and border gaps stay open."""
    vessel_band = np.zeros((60, 120), dtype=bool)
    vessel_band[20:38, 10:110] = True

    # 1-pixel pinhole (area = 1 <= 25) -> should be filled.
    vessel_band[28, 25] = False
    # 4x5 internal pinhole (area = 20 <= 25) -> should be filled.
    vessel_band[26:30, 45:50] = False
    # 6x6 real inter-vessel loop (area = 36 > 25) -> should stay open.
    vessel_band[25:31, 75:81] = False

    # Two short tabs touching the top image border with a 6-px background notch between them.
    vessel_band[0:5, 20:23] = True
    vessel_band[0:5, 25:28] = True

    filled = TubularVesselSegmenter._fill_small_holes(vessel_band, max_hole_area_px=25)

    assert bool(filled[28, 25]) is True
    assert bool(np.all(filled[26:30, 45:50])) is True
    assert bool(np.any(filled[25:31, 75:81])) is False
    assert bool(np.any(filled[0:3, 23:25])) is False


def test_tubular_vessel_segmenter_eliminates_pinhole_skeleton_loops() -> None:
    """`TubularVesselSegmenter.segment` fills small dark pinholes inside a bright vessel band."""
    whole_fish = np.zeros((100, 160), dtype=bool)
    whole_fish[15:85, 15:145] = True

    vasculature = np.full((100, 160), 5, dtype=np.uint8)
    # Bright horizontal trunk vessel band inside the fish.
    vasculature[46:55, 25:135] = 230
    # Dark 3x3 = 9 px pinhole inside the bright vessel band that would otherwise form a loop.
    vasculature[49:52, 78:81] = 5

    seg_without_fill = TubularVesselSegmenter(max_hole_area_px=0)
    seg_with_fill = TubularVesselSegmenter(max_hole_area_px=25)

    mask_unfilled = seg_without_fill.segment(vasculature, whole_fish)
    mask_filled = seg_with_fill.segment(vasculature, whole_fish)

    # Without pinhole filling, the dark center stays False; with pinhole filling, it becomes True.
    assert not bool(mask_unfilled[50, 79])
    assert bool(np.all(mask_filled[49:52, 78:81]))

    # Skeletonizing the filled vessel band produces 0 fake branch points.
    metrics = VesselMetricsAdapter(skeleton_prune_px=5).compute_metrics(
        vessel_roi_mask=mask_filled,
        roi_mask=whole_fish,
        tumor_mask=None,
        config=AnalysisConfigDTO(),
    )
    assert metrics.branch_point_count == 0
