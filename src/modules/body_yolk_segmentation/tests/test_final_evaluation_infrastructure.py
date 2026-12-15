"""Surface distances and final-evaluation metrics on synthetic masks (skipped without torch / MONAI / SciPy)."""

import math

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("monai")
pytest.importorskip("scipy")
np = pytest.importorskip("numpy")

from src.modules.body_yolk_segmentation.infrastructure.final_evaluation_metrics_calculator import (  # noqa: E402
    FinalEvaluationMetricsCalculator,
)
from src.modules.body_yolk_segmentation.infrastructure.surface_distance_calculator import (  # noqa: E402
    SurfaceDistanceCalculator,
)


def _rect(h=60, w=80, r0=10, r1=40, c0=10, c1=50):
    m = np.zeros((h, w), bool)
    m[r0:r1, c0:c1] = True
    return m


def test_identical_masks_have_zero_distance() -> None:
    hd, msd, status = SurfaceDistanceCalculator().compute(_rect(), _rect())
    assert (hd, msd, status) == (0.0, 0.0, "ok")


def test_shifted_rectangle_distances_and_spacing() -> None:
    a, b = _rect(c0=10, c1=50), _rect(c0=13, c1=53)              # shift by 3 columns
    hd, msd, _ = SurfaceDistanceCalculator().compute(a, b)
    assert hd == pytest.approx(3.0)
    assert 0 < msd < 3.0                                          # top / bottom edges overlap partly
    hd_um, msd_um, _ = SurfaceDistanceCalculator(spacing=(2.5, 2.5)).compute(a, b)
    assert hd_um == pytest.approx(2.5 * hd) and msd_um == pytest.approx(2.5 * msd)


def test_empty_masks_are_undefined_with_status() -> None:
    calc, empty = SurfaceDistanceCalculator(), np.zeros((20, 20), bool)
    assert calc.compute(empty, empty) == (None, None, "both_empty")
    assert calc.compute(empty, _rect(20, 20, 2, 8, 2, 8))[2] == "pred_empty"
    assert calc.compute(_rect(20, 20, 2, 8, 2, 8), empty)[2] == "ref_empty"
    with pytest.raises(ValueError):
        calc.compute(empty, np.zeros((20, 21), bool))


def test_matches_monai_definitions_on_random_blobs() -> None:
    from monai.metrics import compute_average_surface_distance, compute_hausdorff_distance
    from scipy import ndimage

    rng = np.random.default_rng(0)
    calc = SurfaceDistanceCalculator()
    for seed in range(5):
        noise = ndimage.gaussian_filter(rng.random((64, 96)), 4)
        a = noise > np.quantile(noise, 0.6)
        b = ndimage.binary_dilation(a, iterations=1 + seed % 3) & (rng.random(a.shape) > 0.02)
        hd, msd, _ = calc.compute(b, a)
        ta, tb = (torch.from_numpy(m[None, None].astype(np.float32)) for m in (a, b))
        assert hd == pytest.approx(float(compute_hausdorff_distance(tb, ta, percentile=95)), abs=1e-4)
        assert msd == pytest.approx(float(compute_average_surface_distance(tb, ta, symmetric=True)), abs=1e-4)


def test_final_metrics_row_regions_precision_recall_and_confusion() -> None:
    ref = np.zeros((40, 60), np.uint8)
    ref[10:30, 5:55] = 1
    ref[15:25, 10:25] = 2
    pred = ref.copy()
    pred[15:25, 25:30] = 2                                         # 50 body pixels predicted as yolk
    row = FinalEvaluationMetricsCalculator().per_image(pred, ref, "s0")
    assert row["dice_whole_body"] == 1.0 and row["hd95_whole_body"] == 0.0
    assert row["recall_yolk"] == 1.0 and row["precision_yolk"] == pytest.approx(150 / 200)
    assert row["precision_body"] == 1.0 and row["recall_body"] == pytest.approx((850 - 50) / 850)
    assert row["conf_body_yolk"] == 50 and row["conf_yolk_yolk"] == 150 and row["conf_bg_bg"] == (40 * 60 - 1000)
    assert row["yolk_ref_area_px"] == 150 and row["yolk_pred_area_px"] == 200
    assert row["hd95_yolk"] > 0 and row["yolk_distance_status"] == "ok"
    no_yolk = pred.copy()
    no_yolk[no_yolk == 2] = 1
    r2 = FinalEvaluationMetricsCalculator().per_image(no_yolk, ref, "s1")
    assert r2["dice_yolk"] == 0.0 and r2["precision_yolk"] is None and r2["recall_yolk"] == 0.0
    assert r2["hd95_yolk"] is None and r2["yolk_distance_status"] == "pred_empty"
    assert not math.isnan(r2["dice_whole_body"])
