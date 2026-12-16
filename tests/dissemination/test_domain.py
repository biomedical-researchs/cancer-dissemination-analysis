"""Domain math for dissemination: primary zone, the four metrics, crosstalk."""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.modules.dissemination.domain.crosstalk import ChannelCrosstalkCorrector
from src.modules.dissemination.domain.dissemination_calculator import DisseminationCalculator
from src.modules.dissemination.domain.models import (
    DISSEMINATED,
    NOT_DISSEMINATED,
    DisseminationMetrics,
    PrimaryZone,
)
from src.modules.dissemination.domain.primary_zone_expander import PrimaryZoneExpander
from src.shared.domain.models import AnatomyMask

H, W = 120, 300


def _anatomy(yolk_box=(40, 80, 40, 80)) -> AnatomyMask:
    body = np.zeros((H, W), bool)
    body[20:100, 10:290] = True
    yolk = np.zeros((H, W), bool)
    r0, r1, c0, c1 = yolk_box
    yolk[r0:r1, c0:c1] = True
    return AnatomyMask(body_mask=body & ~yolk, yolk_mask=yolk)


def _zone(mask: np.ndarray) -> PrimaryZone:
    return PrimaryZone(mask=mask, yolk_area_px=int(mask.sum()), equivalent_yolk_radius_px=0.0,
                       dilation_radius_px=0, expansion_ratio=0.0, clipped_to_body=True)


def _dot(mask: np.ndarray, r: int, c: int, size: int = 2) -> None:
    mask[r:r + size, c:c + size] = True


# --- PrimaryZoneExpander -------------------------------------------------------

def test_primary_zone_radius_is_15_percent_of_equivalent_yolk_radius():
    anatomy = _anatomy()                       # 40x40 yolk = 1600 px
    zone = PrimaryZoneExpander().expand(anatomy, expansion_ratio=0.15)
    r_eq = math.sqrt(1600 / math.pi)
    assert zone.equivalent_yolk_radius_px == pytest.approx(r_eq)
    assert zone.dilation_radius_px == round(r_eq * 0.15) == 3
    assert zone.mask[anatomy.yolk_mask].all()                 # contains the yolk
    assert zone.mask[60, 79 + 3] and not zone.mask[60, 79 + 4]  # grows by exactly r = 3 px


def test_primary_zone_is_clipped_to_the_fish():
    anatomy = _anatomy(yolk_box=(20, 60, 40, 80))  # yolk touches the top body edge
    clipped = PrimaryZoneExpander().expand(anatomy, expansion_ratio=0.5)
    unclipped = PrimaryZoneExpander().expand(anatomy, expansion_ratio=0.5, clip_to_body=False)
    assert not clipped.mask[~anatomy.whole_fish_mask].any()
    assert unclipped.mask[~anatomy.whole_fish_mask].any()


def test_primary_zone_with_zero_ratio_or_empty_yolk():
    assert PrimaryZoneExpander().expand(_anatomy(), expansion_ratio=0).dilation_radius_px == 0
    body = np.zeros((H, W), bool); body[20:100, 10:290] = True
    empty = PrimaryZoneExpander().expand(AnatomyMask(body_mask=body, yolk_mask=np.zeros((H, W), bool)))
    assert empty.area_px == 0


# --- DisseminationCalculator -----------------------------------------------------

def _zone_and_primary():
    zone = np.zeros((H, W), bool)
    zone[40:80, 40:80] = True
    tumor = np.zeros((H, W), bool)
    tumor[50:70, 50:70] = True                 # primary tumor, centroid (59.5, 59.5)
    return zone, tumor


@pytest.mark.parametrize("n_foci, status", [(9, NOT_DISSEMINATED), (10, DISSEMINATED)])
def test_9_vs_10_foci_threshold(n_foci, status):
    zone, tumor = _zone_and_primary()
    for i in range(n_foci):
        _dot(tumor, 30, 120 + i * 10)          # well-separated 2x2 = 4 px foci
    res = DisseminationCalculator().calculate(tumor, _zone(zone), min_focus_px=4, cell_threshold=10)
    assert res.metrics.disseminated_cell_count == n_foci
    assert res.metrics.dissemination_status == status
    assert res.metrics.has_dissemination is (status == DISSEMINATED)


def test_small_specks_and_8_connectivity():
    zone, tumor = _zone_and_primary()
    tumor[30, 150] = True                       # 1 px speck: ignored (< 4 px)
    tumor[30, 160] = tumor[31, 161] = tumor[32, 162] = tumor[33, 163] = True  # diagonal chain: one 4 px focus
    res = DisseminationCalculator().calculate(tumor, _zone(zone), min_focus_px=4)
    assert res.metrics.disseminated_cell_count == 1
    assert res.metrics.disseminated_area_px == 4


def test_area_ratio_and_distances():
    zone, tumor = _zone_and_primary()          # primary 400 px at (59.5, 59.5)
    _dot(tumor, 59, 159, size=2)               # centroid (59.5, 159.5): 100 px away
    _dot(tumor, 59, 259, size=2)               # 200 px away
    res = DisseminationCalculator().calculate(tumor, _zone(zone), pixel_size_um=2.0)
    m = res.metrics
    assert m.primary_tumor_area_px == 400
    assert m.disseminated_area_px == 8
    assert m.disseminated_to_primary_ratio == pytest.approx(8 / 400)
    assert m.mean_dissemination_distance_px == pytest.approx(150.0)
    assert m.max_dissemination_distance_px == pytest.approx(200.0)
    assert m.max_dissemination_distance_um == pytest.approx(400.0)
    assert m.disseminated_area_um2 == pytest.approx(8 * 4.0)
    assert res.injection_center_source == "primary_tumor_centroid"


def test_tumor_spilling_slightly_past_the_yolk_stays_primary():
    zone, tumor = _zone_and_primary()
    tumor[50:70, 70:80] = True                 # still inside the expanded zone
    res = DisseminationCalculator().calculate(tumor, _zone(zone))
    assert res.metrics.disseminated_cell_count == 0
    assert res.metrics.primary_tumor_area_px == int(tumor.sum())


def test_zero_primary_tumor_gives_none_ratio_and_warnings():
    zone = np.zeros((H, W), bool); zone[40:80, 40:80] = True
    tumor = np.zeros((H, W), bool)
    _dot(tumor, 59, 159)
    res = DisseminationCalculator().calculate(tumor, _zone(zone))
    assert res.metrics.disseminated_to_primary_ratio is None
    assert res.metrics.max_dissemination_distance_px == pytest.approx(math.hypot(0, 159.5 - 59.5))
    assert res.injection_center_source == "primary_zone_centroid"
    assert any("ratio is undefined" in w for w in res.warnings)
    assert any("primary zone centroid" in w for w in res.warnings)


def test_no_foci_gives_none_distances():
    zone, tumor = _zone_and_primary()
    m = DisseminationCalculator().calculate(tumor, _zone(zone)).metrics
    assert m.disseminated_cell_count == 0
    assert m.mean_dissemination_distance_px is None and m.max_dissemination_distance_px is None
    assert m.disseminated_to_primary_ratio == 0.0


def test_metrics_value_object_rejects_inconsistent_status():
    with pytest.raises(ValueError):
        DisseminationMetrics(
            disseminated_cell_count=12, has_dissemination=True, dissemination_status=NOT_DISSEMINATED,
            disseminated_area_px=0, disseminated_area_um2=None, primary_tumor_area_px=0,
            disseminated_to_primary_ratio=None, mean_dissemination_distance_px=None,
            max_dissemination_distance_px=None, mean_dissemination_distance_um=None,
            max_dissemination_distance_um=None,
        )


# --- ChannelCrosstalkCorrector ---------------------------------------------------

def test_crosstalk_is_estimated_and_removed_without_erasing_real_cells():
    rng = np.random.default_rng(0)
    fish = np.ones((H, W), bool)
    vessel = np.zeros((H, W), np.uint8)
    vessel[::6, :] = 180                       # bright vessel lines
    tumor = (0.3 * vessel.astype(float) + rng.uniform(0, 3, (H, W))).astype(np.uint8)  # 30% bleed
    tumor[60:63, 100:103] = 220                # a real cell on top of a vessel row
    vessel[60:63, 100:103] = 180
    c = ChannelCrosstalkCorrector()
    k = c.estimate(tumor, vessel, fish)
    assert 0.28 <= k <= 0.35
    corrected = c.correct(tumor, vessel, k)
    assert corrected.dtype == np.uint8
    assert corrected[::6, :50].max() <= 5      # vessel copy gone
    assert corrected[60:63, 100:103].min() >= 150  # real cell kept


def test_crosstalk_returns_zero_when_it_cannot_be_estimated():
    c = ChannelCrosstalkCorrector()
    flat = np.zeros((H, W), np.uint8)
    assert c.estimate(flat, flat, np.ones((H, W), bool)) == 0.0
    assert np.array_equal(c.correct(flat + 7, flat, 0.0), flat + 7)
