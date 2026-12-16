"""Unit tests for `YolkRoiExpander` in `src/angiogenesis/domain/roi_expander.py`.

We test four clear behaviors:
    1. Expanding a valid yolk increases its area using the 25% equivalent-radius rule.
    2. `clip_roi_to_body=True` keeps every ROI pixel inside `whole_fish_mask`.
    3. An empty yolk returns a safe empty ROI without crashing or dividing by zero.
    4. Negative expansion ratios are rejected early with `ValueError`.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.modules.angiogenesis.domain.models import AnatomyMask
from src.modules.angiogenesis.domain.roi_expander import YolkRoiExpander


def test_yolk_roi_expander_grows_area_with_expected_radius() -> None:
    """Expanded ROI must be larger than the yolk and match the R_eq formula."""
    yy, xx = np.ogrid[:100, :100]
    whole_fish = np.ones((100, 100), dtype=bool)
    yolk = ((yy - 50) ** 2 + (xx - 50) ** 2) <= (20 ** 2)
    body = whole_fish & (~yolk)

    anatomy = AnatomyMask(body_mask=body, yolk_mask=yolk)
    expander = YolkRoiExpander()

    roi = expander.expand(anatomy, yolk_expansion_ratio=0.25, clip_roi_to_body=True)

    expected_r_eq = math.sqrt(anatomy.yolk_area_px / math.pi)
    expected_dilation = max(1, round(expected_r_eq * 0.25))

    assert roi.yolk_area_px == anatomy.yolk_area_px
    assert math.isclose(roi.equivalent_yolk_radius_px, expected_r_eq, rel_tol=1e-6)
    assert roi.dilation_radius_px == expected_dilation
    assert roi.area_px > anatomy.yolk_area_px


def test_yolk_roi_expander_clips_strictly_to_whole_fish() -> None:
    """When `clip_roi_to_body=True`, expanded yolk cannot spill outside the fish."""
    body = np.zeros((60, 60), dtype=bool)
    body[20:45, 10:50] = True

    # Place yolk right along the top border of the fish (row 20) so upward
    # dilation would leave the fish unless clipped.
    yolk = np.zeros((60, 60), dtype=bool)
    yolk[20:30, 20:36] = True
    body_excl_yolk = body & (~yolk)

    anatomy = AnatomyMask(body_mask=body_excl_yolk, yolk_mask=yolk)
    expander = YolkRoiExpander()

    clipped_roi = expander.expand(
        anatomy, yolk_expansion_ratio=0.5, clip_roi_to_body=True
    )
    unclipped_roi = expander.expand(
        anatomy, yolk_expansion_ratio=0.5, clip_roi_to_body=False
    )

    assert not np.any(clipped_roi.mask & (~anatomy.whole_fish_mask))
    assert np.any(unclipped_roi.mask & (~anatomy.whole_fish_mask))
    assert unclipped_roi.area_px > clipped_roi.area_px


def test_yolk_roi_expander_handles_empty_yolk_gracefully() -> None:
    """An empty yolk mask must return a zero-area ROI with zero dilation radius."""
    body = np.ones((40, 40), dtype=bool)
    empty_yolk = np.zeros((40, 40), dtype=bool)

    anatomy = AnatomyMask(body_mask=body, yolk_mask=empty_yolk)
    roi = YolkRoiExpander().expand(anatomy)

    assert roi.area_px == 0
    assert roi.yolk_area_px == 0
    assert roi.equivalent_yolk_radius_px == 0.0
    assert roi.dilation_radius_px == 0


def test_yolk_roi_expander_rejects_negative_ratio() -> None:
    """Negative expansion ratios are physically meaningless and must raise ValueError."""
    anatomy = AnatomyMask(
        body_mask=np.ones((20, 20), dtype=bool),
        yolk_mask=np.zeros((20, 20), dtype=bool),
    )
    with pytest.raises(ValueError, match="yolk_expansion_ratio"):
        YolkRoiExpander().expand(anatomy, yolk_expansion_ratio=-0.1)
