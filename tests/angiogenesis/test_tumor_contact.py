"""Unit tests for `TumorVesselContactCalculator` in `domain/tumor_contact.py`.

We verify:
    1. Full direct overlap gives a contact ratio of 1.0 when margin is 0.
    2. Contact margin (`contact_margin_px=2`) detects vessels touching the outer
       edge of a tumor even without direct pixel overlap.
    3. Distant vessels give a contact ratio of 0.0.
    4. Normalization divides ONLY by `Area(Tumor_ROI)`, never by the wider ROI.
    5. Even if thick vessels surround a tiny tumor, contact ratio stays <= 1.0.
    6. Missing tumor (`None`) returns `contact_ratio=None` with no warning.
    7. Empty tumor (`0` pixels in ROI) returns `contact_ratio=None` with a clear
       division-by-zero warning.
"""

from __future__ import annotations

import math

import numpy as np

from src.modules.angiogenesis.domain.tumor_contact import TumorVesselContactCalculator


def test_full_overlap_returns_one_when_margin_is_zero() -> None:
    """When vessels cover every tumor pixel and margin is 0, ratio must be 1.0."""
    tumor = np.zeros((30, 30), dtype=bool)
    tumor[10:15, 10:15] = True  # 25 px tumor

    vessels = tumor.copy()
    calc = TumorVesselContactCalculator()

    result = calc.calculate(vessels, tumor, contact_margin_px=0)
    assert result.contact_ratio is not None
    assert math.isclose(result.contact_ratio, 1.0, rel_tol=1e-6)
    assert result.tumor_roi_area_px == 25
    assert result.contact_vessel_area_px == 25
    assert result.warning is None


def test_contact_margin_captures_adjacent_non_overlapping_vessels() -> None:
    """A vessel 1-2 pixels next to the tumor must count when `contact_margin_px=2`."""
    tumor = np.zeros((30, 30), dtype=bool)
    tumor[10:14, 10:15] = True  # 20 px tumor (rows 10..13, cols 10..14)

    # Place a vessel 2 pixels below the tumor (row 15, cols 10..14 -> 5 pixels).
    vessels = np.zeros((30, 30), dtype=bool)
    vessels[15, 10:15] = True

    calc = TumorVesselContactCalculator()

    strict_overlap = calc.calculate(vessels, tumor, contact_margin_px=0)
    margin_contact = calc.calculate(vessels, tumor, contact_margin_px=2)

    assert strict_overlap.contact_ratio == 0.0
    assert margin_contact.contact_ratio is not None
    assert math.isclose(margin_contact.contact_ratio, 5.0 / 20.0, rel_tol=1e-6)


def test_zero_overlap_when_vessels_are_far_from_tumor() -> None:
    """Vessels far outside the tumor contact margin must yield 0.0."""
    tumor = np.zeros((40, 40), dtype=bool)
    tumor[5:10, 5:10] = True

    vessels = np.zeros((40, 40), dtype=bool)
    vessels[30:35, 30:35] = True

    result = TumorVesselContactCalculator().calculate(
        vessels, tumor, contact_margin_px=2
    )
    assert result.contact_ratio == 0.0
    assert result.warning is None


def test_normalized_strictly_by_tumor_area_not_wider_roi() -> None:
    """Changing the wider ROI size must not alter the tumor-normalized contact ratio."""
    tumor = np.zeros((60, 60), dtype=bool)
    tumor[20:28, 20:25] = True  # 40 px tumor (rows 20..27)

    vessels = np.zeros((60, 60), dtype=bool)
    vessels[20:22, 20:25] = True  # rows 20..21; with margin=2 covers rows 20..23 (20 px)

    small_roi = np.zeros((60, 60), dtype=bool)
    small_roi[15:35, 15:35] = True

    huge_roi = np.ones((60, 60), dtype=bool)

    calc = TumorVesselContactCalculator()
    res_small = calc.calculate(vessels, tumor, contact_margin_px=2, roi_mask=small_roi)
    res_huge = calc.calculate(vessels, tumor, contact_margin_px=2, roi_mask=huge_roi)

    assert res_small.contact_ratio == res_huge.contact_ratio == 0.5


def test_small_tumor_surrounded_by_thick_vessels_stays_bounded_at_one() -> None:
    """Even if thick vessels completely surround a tiny tumor, ratio stays <= 1.0."""
    tumor = np.zeros((30, 30), dtype=bool)
    tumor[14:17, 14:17] = True  # 9 px tiny tumor

    vessels = np.zeros((30, 30), dtype=bool)
    vessels[8:23, 8:23] = True  # thick surrounding vessel block

    result = TumorVesselContactCalculator().calculate(
        vessels, tumor, contact_margin_px=2
    )
    assert result.contact_ratio == 1.0
    assert result.contact_vessel_area_px == 9


def test_missing_tumor_for_healthy_fish_returns_none_without_warning() -> None:
    """Healthy control fish have `tumor_roi_mask=None` and must produce no warning."""
    vessels = np.ones((20, 20), dtype=bool)
    result = TumorVesselContactCalculator().calculate(vessels, tumor_roi_mask=None)

    assert result.contact_ratio is None
    assert result.tumor_roi_area_px == 0
    assert result.warning is None


def test_empty_tumor_protects_against_division_by_zero_with_warning() -> None:
    """An all-False tumor mask must return `contact_ratio=None` and a clear warning."""
    vessels = np.ones((20, 20), dtype=bool)
    empty_tumor = np.zeros((20, 20), dtype=bool)

    result = TumorVesselContactCalculator().calculate(vessels, empty_tumor)

    assert result.contact_ratio is None
    assert result.tumor_roi_area_px == 0
    assert result.warning is not None
    assert "0 pixels" in result.warning
