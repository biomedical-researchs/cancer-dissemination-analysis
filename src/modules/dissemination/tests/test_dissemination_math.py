"""Deterministic synthetic cases with analytically known answers (skipped without NumPy / SciPy).

All inputs are drawn rectangles: SYNTHETIC test data, not biological measurements.
"""

import json
import os

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")
from PIL import Image  # noqa: E402

from src.modules.dissemination.application.dtos.fluorescence_detection import FluorescenceDetection  # noqa: E402
from src.modules.dissemination.domain.entities.dissemination_error import DisseminationError  # noqa: E402
from src.modules.dissemination.domain.entities.fluorescence_detection_settings import (  # noqa: E402
    FluorescenceDetectionSettings,
)
from src.modules.dissemination.infrastructure.dissemination_report_writer import DisseminationReportWriter  # noqa: E402
from src.modules.dissemination.infrastructure.pillow_fluorescence_image_loader import (  # noqa: E402
    PillowFluorescenceImageLoader,
)
from src.modules.dissemination.infrastructure.scipy_dissemination_quantifier import (  # noqa: E402
    ScipyDisseminationQuantifier,
)
from src.modules.dissemination.infrastructure.scipy_fluorescence_detector import ScipyFluorescenceDetector  # noqa: E402
from src.shared.contracts.anatomical_segmentation import AnatomicalSegmentation  # noqa: E402
from src.shared.contracts.model_provenance import ModelProvenance  # noqa: E402
from src.shared.exceptions import InvalidImageError  # noqa: E402

H, W = 60, 200
SETTINGS = FluorescenceDetectionSettings()


def anatomy(body=(10, 50, 10, 190), yolk=(20, 40, 20, 60)):
    label = np.zeros((H, W), np.uint8)
    label[body[0]:body[1], body[2]:body[3]] = 1
    if yolk:
        label[yolk[0]:yolk[1], yolk[2]:yolk[3]] = 2
    return AnatomicalSegmentation(source="SYNTHETIC", label_map=label, whole_body_mask=label > 0,
                                  yolk_mask=label == 2, body_excluding_yolk_mask=label == 1, height=H, width=W,
                                  provenance=ModelProvenance("body_yolk_segmentation", "v2", "a" * 64, "r", "cpu"))


def quantify(mask, anat=None, settings=SETTINGS):
    det = FluorescenceDetection(mask=mask, signal=mask.astype(float), threshold=0.5, background_level=0.0,
                                saturated_fraction=0.0)
    return ScipyDisseminationQuantifier().quantify(mask.astype(np.uint8), det, anat or anatomy(), settings)


# ---------------- quantification ----------------

def test_areas_percentage_clusters_and_exclusion():
    mask = np.zeros((H, W), bool)
    mask[25:35, 30:40] = True        # 100 px inside the yolk sac (rows 20-39, cols 20-59)
    mask[25:30, 70:74] = True        # 20 px in the body outside the yolk sac
    mask[2:5, 100:103] = True        # 9 px outside the body -> excluded
    a = quantify(mask)
    m = a.measurement
    assert (m.total_fluorescent_area_px, m.yolk_fluorescent_area_px, m.disseminated_fluorescent_area_px) == (120, 100, 20)
    assert m.dissemination_percent == pytest.approx(100 * 20 / 120)
    assert (m.cluster_count, m.yolk_cluster_count, m.disseminated_cluster_count) == (2, 1, 1)
    assert m.excluded_outside_body_px == 9
    assert m.whole_body_area_px == 40 * 180 and m.yolk_area_px == 20 * 40
    # disseminated block: rows inside the yolk's row range, columns 70..73; nearest yolk column is 59
    expected = np.repeat(np.arange(70, 74) - 59, 5).astype(float)          # 11, 12, 13, 14 (5 rows each)
    assert m.distance_to_yolk_mean_px == pytest.approx(expected.mean())
    assert m.distance_to_yolk_median_px == pytest.approx(np.median(expected))
    assert m.distance_to_yolk_max_px == pytest.approx(14.0)


def test_diagonal_euclidean_distance():
    mask = np.zeros((H, W), bool)
    mask[39 + 3, 59 + 4] = True      # 3 rows below and 4 columns right of the yolk corner (39, 59)
    m = quantify(mask).measurement
    assert m.distance_to_yolk_max_px == pytest.approx(5.0) and m.distance_to_yolk_mean_px == pytest.approx(5.0)


def test_adjacent_pixel_is_one_pixel_away():
    mask = np.zeros((H, W), bool)
    mask[30, 60] = True
    assert quantify(mask).measurement.distance_to_yolk_max_px == 1.0


def test_no_fluorescence_gives_undefined_ratios():
    a = quantify(np.zeros((H, W), bool))
    m = a.measurement
    assert m.total_fluorescent_area_px == 0 and m.dissemination_percent is None
    assert m.distance_to_yolk_mean_px is None and m.cluster_count == 0
    assert "NO_FLUORESCENCE_IN_BODY" in [w.code for w in a.warnings]


def test_all_fluorescence_in_yolk_is_zero_percent_and_no_distance():
    mask = np.zeros((H, W), bool)
    mask[22:38, 22:58] = True
    m = quantify(mask).measurement
    assert m.dissemination_percent == 0.0 and m.distance_to_yolk_mean_px is None
    assert m.disseminated_cluster_count == 0 and m.yolk_cluster_count == 1


def test_cluster_crossing_yolk_boundary_is_split_in_parts_but_counted_once():
    mask = np.zeros((H, W), bool)
    mask[28:32, 55:65] = True        # cols 55-59 in yolk, 60-64 outside
    m = quantify(mask).measurement
    assert (m.cluster_count, m.yolk_cluster_count, m.disseminated_cluster_count) == (1, 1, 1)
    assert (m.yolk_fluorescent_area_px, m.disseminated_fluorescent_area_px) == (20, 20)
    assert m.distance_to_yolk_max_px == pytest.approx(5.0)


def test_partition_identity_on_random_masks():
    rng = np.random.default_rng(7)
    for _ in range(20):
        a = quantify(rng.random((H, W)) > 0.7)
        m = a.measurement
        assert m.total_fluorescent_area_px == m.yolk_fluorescent_area_px + m.disseminated_fluorescent_area_px
        assert not np.any(a.yolk_fluorescence & a.disseminated_fluorescence)
        assert not np.any(a.fluorescence_in_body & ~np.asarray(a.anatomy.whole_body_mask))


def test_missing_yolk_mask_and_mostly_outside_warning():
    mask = np.zeros((H, W), bool)
    mask[25:30, 70:74] = True
    mask[0:8, 0:50] = True           # 400 px outside the body > 20 inside
    a = quantify(mask, anatomy(yolk=None))
    codes = [w.code for w in a.warnings]
    assert "NO_YOLK_FOR_DISTANCES" in codes and "FLUORESCENCE_MOSTLY_OUTSIDE_BODY" in codes
    assert a.measurement.distance_to_yolk_mean_px is None and a.measurement.dissemination_percent == 100.0


def test_calibration_converts_units_only_when_given():
    mask = np.zeros((H, W), bool)
    mask[25:30, 70:74] = True
    d = quantify(mask, settings=FluorescenceDetectionSettings(pixel_size_um=2.0)).measurement.as_dict()
    assert d["disseminated_fluorescent_area_um2"] == pytest.approx(20 * 4.0)
    assert d["distance_to_yolk_max_um"] == pytest.approx(28.0) and d["distance_unit"].startswith("pixel and micro")
    d = quantify(mask).measurement.as_dict()
    assert d["distance_to_yolk_max_um"] is None and d["distance_unit"] == "pixel"


# ---------------- detection ----------------

def noisy_image(seed=0):
    rng = np.random.default_rng(seed)
    img = 20 + rng.normal(0, 2, (H, W))
    img[25:30, 70:75] += 100         # 25 px spot inside the body
    img[30:33, 30:33] += 100         # 9 px spot
    img[45, 150] += 100              # 1 px speck (removed by min_object_px)
    return np.clip(img, 0, 255).astype(np.uint8)


def test_robust_threshold_detects_spots_exactly_and_removes_specks():
    det = ScipyFluorescenceDetector().detect(noisy_image(), anatomy().whole_body_mask, SETTINGS)
    expected = np.zeros((H, W), bool)
    expected[25:30, 70:75] = True
    expected[30:33, 30:33] = True
    assert np.array_equal(det.mask, expected)
    assert det.background_level == pytest.approx(20, abs=1)          # median outside the body
    assert 4 < det.threshold < 20                                       # ~ 5 x 1.4826 x MAD of N(0, 2), subtracted units


@pytest.mark.parametrize("settings", [
    FluorescenceDetectionSettings(threshold="otsu"),
    FluorescenceDetectionSettings(threshold="fixed", fixed_threshold=50),
    FluorescenceDetectionSettings(background="tophat", background_radius_px=8),
    FluorescenceDetectionSettings(background="gaussian", background_radius_px=15),
    FluorescenceDetectionSettings(background="none", threshold="fixed", fixed_threshold=70),
])
def test_all_methods_find_the_two_spots(settings):
    det = ScipyFluorescenceDetector().detect(noisy_image(), anatomy().whole_body_mask, settings)
    assert det.mask[25:30, 70:75].all() and det.mask[30:33, 30:33].all()
    assert int(det.mask.sum()) <= 25 + 9 + 4      # nothing else beyond a few edge pixels


def test_opening_removes_thin_lines_but_keeps_wide_rectangles():
    img = np.full((H, W), 10, np.uint8)
    img[20:30, 80:90] = 200          # 10 x 10 block
    img[35, 100:180] = 200           # 1-px-wide line (80 px)
    det = ScipyFluorescenceDetector().detect(img, anatomy().whole_body_mask,
                                             FluorescenceDetectionSettings(opening_radius_px=1, threshold="fixed",
                                                                           fixed_threshold=50))
    assert int(det.mask.sum()) == 100 and det.mask[20:30, 80:90].all()


def test_min_threshold_floor_and_saturation():
    img = np.full((H, W), 10, np.uint8)
    img[20:30, 80:90] = 255
    det = ScipyFluorescenceDetector().detect(img, anatomy().whole_body_mask,
                                             FluorescenceDetectionSettings(min_threshold=300))
    assert det.threshold == 300 and not det.mask.any()
    det = ScipyFluorescenceDetector().detect(img, anatomy().whole_body_mask, SETTINGS)
    assert det.saturated_fraction == 1.0
    a = ScipyDisseminationQuantifier().quantify(img, det, anatomy(), SETTINGS)
    assert "SATURATED_FLUORESCENCE" in [w.code for w in a.warnings]


def test_detector_rejects_misaligned_shapes_and_settings_are_validated():
    with pytest.raises(DisseminationError):
        ScipyFluorescenceDetector().detect(np.zeros((H, W + 1)), anatomy().whole_body_mask, SETTINGS)
    for bad in ({"background": "rolling"}, {"threshold": "magic"}, {"min_object_px": 0}, {"pixel_size_um": -1}):
        with pytest.raises(DisseminationError):
            FluorescenceDetectionSettings(**bad)


# ---------------- loader and report ----------------

def test_loader_channels_bit_depths_and_refusals(tmp_path):
    loader = PillowFluorescenceImageLoader()
    rgb = np.zeros((H, W, 3), np.uint8)
    rgb[..., 0], rgb[..., 1] = 200, 50
    Image.fromarray(rgb).save(tmp_path / "rgb.png")
    assert (loader.load(str(tmp_path / "rgb.png"), "red") == 200).all()
    assert (loader.load(str(tmp_path / "rgb.png"), "green") == 50).all()
    Image.fromarray(np.full((H, W), 4000, np.uint16)).save(tmp_path / "s16.png")
    out = loader.load(str(tmp_path / "s16.png"), "red")
    assert out.shape == (H, W) and int(out.max()) == 4000
    frames = [Image.fromarray(np.zeros((H, W), np.uint8))] * 2
    frames[0].save(tmp_path / "stack.tif", save_all=True, append_images=frames[1:])
    with pytest.raises(InvalidImageError, match="multi-page"):
        loader.load(str(tmp_path / "stack.tif"), "red")
    with pytest.raises(InvalidImageError, match="not found"):
        loader.load(str(tmp_path / "nope.png"), "red")


def test_report_writer_outputs(tmp_path):
    mask = np.zeros((H, W), bool)
    mask[25:35, 30:40] = True
    mask[25:30, 70:74] = True
    a = quantify(mask)
    w = DisseminationReportWriter(label="SYNTHETIC TEST")
    paths = w.write(a, np.full((H, W), 128, np.uint8), SETTINGS, str(tmp_path), "case")
    for key in ("overlay", "heatmap", "summary", "fluorescence_mask", "disseminated_mask", "json"):
        assert os.path.isfile(paths[key])
    assert Image.open(paths["overlay"]).size == (W, H)                     # native resolution, no resizing
    rec = json.load(open(paths["json"]))
    assert rec["label"] == "SYNTHETIC TEST" and rec["measurement"]["disseminated_fluorescent_area_px"] == 20
    assert any("NOT counts of individual cancer cells" in n for n in rec["notes"])
    w.write_csv([w.csv_row(a, "case")], str(tmp_path / "r.csv"))
    assert "dissemination_percent" in open(tmp_path / "r.csv").read().splitlines()[0]


# ---------------- end to end with the real Model 1 V2 checkpoint (skipped if absent) ----------------

def test_synthetic_demo_end_to_end_with_real_checkpoint(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("monai")
    import config
    import main

    if not os.path.isfile(os.path.join(str(config.MODEL1_DIR), "best.pt")):
        pytest.skip("deployed best.pt not present locally")
    assert main.main(["--synthetic-demo", str(tmp_path)]) == 0
    rec = json.load(open(tmp_path / "SYNTHETIC_larva_brightfield_dissemination.json"))
    assert rec["label"].startswith("SYNTHETIC DEMONSTRATION")
    m = rec["measurement"]
    # planted: 5 trunk spots (areas 49+29+29+49+13 = 169 px) and one 49 px spot outside the larva
    assert m["disseminated_cluster_count"] == 5 and m["disseminated_fluorescent_area_px"] == 169
    assert m["excluded_outside_body_px"] == 49
    assert m["total_fluorescent_area_px"] == m["yolk_fluorescent_area_px"] + m["disseminated_fluorescent_area_px"]
    assert (tmp_path / "dissemination_results.csv").is_file()
    # misaligned pair is refused
    bf = tmp_path / "inputs" / "SYNTHETIC_larva_brightfield.png"
    small = tmp_path / "small_red.png"
    Image.fromarray(np.zeros((190, 1000), np.uint8)).save(small)
    assert main.main(["--image", str(bf), "--fluorescence", str(small), "--output-dir", str(tmp_path / "x")]) == 1
