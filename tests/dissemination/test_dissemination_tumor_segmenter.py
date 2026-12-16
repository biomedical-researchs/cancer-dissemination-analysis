"""`DisseminationTumorSegmenter`: small cells found, MAD=0 and blank images safe."""

from __future__ import annotations

import numpy as np
import pytest

from src.modules.dissemination.infrastructure.segmenters.dissemination_tumor_segmenter import (
    DisseminationTumorSegmenter,
)

H, W = 100, 400


def _fish() -> np.ndarray:
    fish = np.zeros((H, W), bool)
    fish[20:80, 10:390] = True
    return fish


def test_finds_primary_tumor_and_tiny_tail_cells():
    img = np.zeros((H, W), np.uint8)
    img[40:60, 40:70] = 230                    # primary tumor
    for c in (200, 250, 300, 350):
        img[50:52, c:c + 2] = 160              # 4 px single cells in the tail
    mask = DisseminationTumorSegmenter().segment(img, _fish())
    assert mask[45, 50]
    for c in (200, 250, 300, 350):
        assert mask[50:52, c:c + 2].any(), c


def test_mad_zero_background_does_not_flag_one_step_brighter_pixels():
    """Old bug: median + k*MAD with MAD = 0 made every pixel above the median 'tumor'."""
    img = np.full((H, W), 10, np.uint8)        # almost all fish pixels identical -> MAD = 0
    img[::7, ::5] = 12                         # faint 1-2 step noise everywhere
    img[50:52, 200:202] = 150                  # one real cell
    mask = DisseminationTumorSegmenter().segment(img, _fish())
    assert mask[50:52, 200:202].all()
    assert int(mask.sum()) <= 16               # only the real cell (plus smoothing rim)


@pytest.mark.parametrize("value", [0, 37, 255])
def test_constant_image_gives_empty_mask(value):
    """Old bug: a blank or constant channel produced a full-frame false positive."""
    img = np.full((H, W), value, np.uint8)
    assert not DisseminationTumorSegmenter().segment(img, _fish()).any()


def test_low_contrast_noise_only_gives_empty_mask():
    rng = np.random.default_rng(1)
    img = rng.integers(0, 12, (H, W)).astype(np.uint8)
    assert not DisseminationTumorSegmenter().segment(img, _fish()).any()


def test_nothing_outside_the_fish_and_empty_fish():
    img = np.zeros((H, W), np.uint8)
    img[0:5, 0:5] = 255                        # bright corner outside the fish (scale bar)
    img[50:52, 200:202] = 150
    mask = DisseminationTumorSegmenter().segment(img, _fish())
    assert not mask[~_fish()].any() and mask[50:52, 200:202].all()
    assert not DisseminationTumorSegmenter().segment(img, np.zeros((H, W), bool)).any()


def test_16_bit_and_float_inputs_use_the_same_scale():
    img8 = np.zeros((H, W), np.uint8)
    img8[50:52, 200:202] = 150
    seg = DisseminationTumorSegmenter()
    m8 = seg.segment(img8, _fish())
    m16 = seg.segment(img8.astype(np.uint16) * 257, _fish())
    mf = seg.segment(img8.astype(np.float32) / 255.0, _fish())
    assert np.array_equal(m8, m16) and np.array_equal(m8, mf)


def test_shape_mismatch_raises():
    with pytest.raises(ValueError):
        DisseminationTumorSegmenter().segment(np.zeros((10, 10)), np.zeros((10, 11), bool))
