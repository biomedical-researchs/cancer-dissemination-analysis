"""Domain value objects: padding, overlap scores, early stopping, class indices."""

import pytest

from src.modules.body_yolk_segmentation.domain.entities.body_yolk_segmentation_error import (
    BodyYolkSegmentationError,
)
from src.modules.body_yolk_segmentation.domain.entities.early_stopping_state import EarlyStoppingState
from src.modules.body_yolk_segmentation.domain.entities.overlap_scores import OverlapScores
from src.modules.body_yolk_segmentation.domain.entities.padding_plan import PaddingPlan
from src.modules.body_yolk_segmentation.domain.entities.segmentation_class import SegmentationClass


def test_padding_plan_s_biad954_lateral_shape() -> None:
    plan = PaddingPlan.for_shape(190, 1024, 16)
    assert (plan.top, plan.bottom, plan.left, plan.right) == (1, 1, 0, 0)
    assert (plan.padded_height, plan.padded_width) == (192, 1024)
    rows, cols = plan.crop_slices()
    assert (rows.start, rows.stop, cols.start, cols.stop) == (1, 191, 0, 1024)


@pytest.mark.parametrize("h,w", [(1, 1), (17, 33), (192, 1024), (255, 300)])
def test_padding_plan_is_divisible_and_reversible(h: int, w: int) -> None:
    plan = PaddingPlan.for_shape(h, w, 16)
    assert plan.padded_height % 16 == 0 and plan.padded_width % 16 == 0
    assert 0 <= plan.bottom - plan.top <= 1 and 0 <= plan.right - plan.left <= 1
    rows, cols = plan.crop_slices()
    assert rows.stop - rows.start == h and cols.stop - cols.start == w


def test_padding_plan_rejects_invalid_input() -> None:
    with pytest.raises(BodyYolkSegmentationError):
        PaddingPlan.for_shape(0, 10, 16)
    with pytest.raises(BodyYolkSegmentationError):
        PaddingPlan.for_shape(10, 10, 0)


def test_overlap_scores() -> None:
    s = OverlapScores(true_positive=8, false_positive=2, false_negative=2)
    assert s.dice == pytest.approx(16 / 20)
    assert s.iou == pytest.approx(8 / 12)
    empty = OverlapScores(0, 0, 0)
    assert empty.dice is None and empty.iou is None
    assert OverlapScores(0, 5, 0).dice == 0.0
    assert (s + OverlapScores(1, 1, 1)) == OverlapScores(9, 3, 3)


def test_early_stopping_patience_and_roundtrip() -> None:
    es = EarlyStoppingState(patience=2)
    assert es.update(0.5, 1) is True
    assert es.update(0.5, 2) is False  # equal is not an improvement
    restored = EarlyStoppingState.from_dict(es.to_dict())
    assert restored.update(0.4, 3) is False
    assert restored.should_stop and restored.best_epoch == 1 and restored.best_value == 0.5
    with pytest.raises(BodyYolkSegmentationError):
        restored.update(float("nan"), 4)
    with pytest.raises(BodyYolkSegmentationError):
        EarlyStoppingState(patience=0)


def test_segmentation_classes() -> None:
    assert [int(c) for c in SegmentationClass] == [0, 1, 2]
    assert SegmentationClass.count() == 3
