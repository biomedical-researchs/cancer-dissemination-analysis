"""Model 1 integration: input policy, artifact verification, provider use case (standard library only; CI)."""

import copy

import pytest

from src.modules.body_yolk_segmentation.application.dtos.model_artifact_spec import ModelArtifactSpec
from src.modules.body_yolk_segmentation.application.dtos.parity_tolerances import ParityTolerances
from src.modules.body_yolk_segmentation.application.dtos.segmentation_result import SegmentationResult
from src.modules.body_yolk_segmentation.application.dtos.training_config import TrainingConfig
from src.modules.body_yolk_segmentation.application.interfaces.body_yolk_segmenter import IBodyYolkSegmenter
from src.modules.body_yolk_segmentation.application.interfaces.brightfield_image_loader import IBrightfieldImageLoader
from src.modules.body_yolk_segmentation.application.interfaces.mask_quality_inspector import IMaskQualityInspector
from src.modules.body_yolk_segmentation.application.use_cases.produce_anatomical_segmentation import (
    ProduceAnatomicalSegmentationUseCase,
)
from src.modules.body_yolk_segmentation.application.use_cases.validate_brightfield_input import (
    ValidateBrightfieldInputUseCase,
)
from src.modules.body_yolk_segmentation.application.use_cases.verify_model_artifact import VerifyModelArtifactUseCase
from src.modules.body_yolk_segmentation.domain.entities.body_yolk_segmentation_error import (
    BodyYolkSegmentationError,
)
from src.modules.body_yolk_segmentation.domain.entities.image_input_policy import ImageInputPolicy
from src.modules.body_yolk_segmentation.domain.entities.mask_quality_thresholds import MaskQualityThresholds
from src.shared.contracts.anatomical_segmentation_provider import IAnatomicalSegmentationProvider
from src.shared.contracts.model_provenance import ModelProvenance
from src.shared.contracts.quality_warning import QualityWarning
from src.shared.exceptions import InvalidImageError
from tests.fakes import Grid, Shaped

SHA = "6ee00f337b5732053162206e860027526a8ff9cffd5b8520885a85bc58fb27c8"


# ---------------- input policy ----------------

def test_policy_accepts_only_the_validated_domain():
    p = ImageInputPolicy()
    assert p.violations("uint8", (190, 1024)) == []
    assert p.violations("uint8", (190, 1024, 3)) == []


@pytest.mark.parametrize("dtype, shape, fragment", [
    ("uint16", (190, 1024), "8-bit"),
    ("float32", (190, 1024), "8-bit"),
    ("uint8", (190, 512), "190x512"),
    ("uint8", (380, 2048), "not resized"),
    ("uint8", (1024, 190), "rotated"),
    ("uint8", (190, 1024, 4), "4 channels"),
    ("uint8", (190, 1024, 1), "1 channels"),
    ("uint8", (1, 190, 1024, 3), "not an image"),
    ("uint8", (1024,), "not an image"),
])
def test_policy_rejects_everything_else(dtype, shape, fragment):
    problems = ImageInputPolicy().violations(dtype, shape)
    assert problems and any(fragment in p for p in problems)


def test_validator_raises_with_all_reasons():
    v = ValidateBrightfieldInputUseCase(ImageInputPolicy())
    v.execute(Shaped((190, 1024)))
    with pytest.raises(InvalidImageError) as exc:
        v.execute(Shaped((100, 100), "uint16"), source="a.tif")
    assert "a.tif" in str(exc.value) and "8-bit" in str(exc.value) and "100x100" in str(exc.value)
    with pytest.raises(InvalidImageError, match="NumPy image array"):
        v.execute([[1, 2], [3, 4]])


def test_quality_thresholds_validate_their_ranges():
    MaskQualityThresholds()
    with pytest.raises(BodyYolkSegmentationError):
        MaskQualityThresholds(yolk_to_whole_body_fraction=(0.5, 0.1))
    with pytest.raises(BodyYolkSegmentationError):
        MaskQualityThresholds(min_component_px=0)


def test_parity_tolerances_are_fixed_values():
    assert ParityTolerances().as_dict() == {"max_abs_probability_diff": 1e-2, "max_label_disagreement": 5e-4,
                                           "min_dice_vs_reference": 0.999, "max_reference_dice_abs_diff": 1e-3}


# ---------------- artifact verification ----------------

def _config():
    return TrainingConfig(dataset_version="model1_lateral_v1", split_version="v1.1-uncertain-pairs",
                          norm_mean=193.6598, norm_std=53.7949, max_epochs=100, learning_rate=3e-5,
                          early_stopping_patience=25)


def _artifact():
    cfg = _config()
    spec = ModelArtifactSpec(checkpoint_sha256=SHA, run_id="run_ft-v2", model_version="v2", preferred_model="V2",
                             epoch=7, config_fingerprint=cfg.fingerprint(), norm_mean=193.6598, norm_std=53.7949)
    checkpoint = {"run_id": "run_ft-v2", "model_version": "v2", "epoch": 7, "selection_metric": "val_fg_dice",
                  "config": cfg.to_dict(), "config_fingerprint": cfg.fingerprint(), "test_split_used": False}
    preferred = {"preferred_model": "V2", "preferred_checkpoint_sha256": SHA}
    evaluation = {"pipeline_test": False, "model": {"checkpoint_sha256": SHA, "preferred_model": "V2"}}
    return spec, checkpoint, preferred, evaluation


def test_verification_passes_for_the_pinned_artifact():
    spec, ckpt, pref, ev = _artifact()
    report = VerifyModelArtifactUseCase().execute(spec, checkpoint_sha256=SHA, checkpoint=ckpt, preferred=pref,
                                                  evaluation_summary=ev)
    assert report.is_compatible, report.violations
    assert {"checkpoint_sha256", "norm_mean", "config_consistent", "evaluation_sha256"} <= set(report.checked)
    report = VerifyModelArtifactUseCase().execute(spec, checkpoint_sha256=SHA, checkpoint=ckpt, preferred=pref)
    assert report.is_compatible and "evaluation_sha256" not in report.checked


def _mutate(path, value):
    spec, ckpt, pref, ev = _artifact()
    target = {"ckpt": ckpt, "pref": pref, "ev": ev}
    obj = target[path[0]]
    for key in path[1:-1]:
        obj = obj[key]
    obj[path[-1]] = value
    return spec, ckpt, pref, ev


@pytest.mark.parametrize("path, value, fragment", [
    (("ckpt", "epoch"), 8, "epoch"),
    (("ckpt", "run_id"), "other", "run_id"),
    (("ckpt", "model_version"), "v1", "model_version"),
    (("ckpt", "test_split_used"), True, "test split"),
    (("ckpt", "selection_metric"), "val_loss", "selection_metric"),
    (("ckpt", "config", "norm_mean"), 190.0, "preprocessing changed"),
    (("ckpt", "config", "norm_std"), 50.0, "preprocessing changed"),
    (("ckpt", "config", "pad_divisor"), 32, "pad_divisor"),
    (("ckpt", "config", "unet_dropout"), 0.1, "fingerprint"),
    (("ckpt", "config_fingerprint"), "0" * 64, "config_fingerprint"),
    (("pref", "preferred_model"), "V1", "names 'V1'"),
    (("pref", "preferred_checkpoint_sha256"), "b" * 64, "locks another checkpoint"),
    (("ev", "model", "checkpoint_sha256"), "b" * 64, "evaluated another checkpoint"),
    (("ev", "pipeline_test"), True, "pipeline test"),
])
def test_verification_refuses_any_deviation(path, value, fragment):
    spec, ckpt, pref, ev = _mutate(path, value)
    report = VerifyModelArtifactUseCase().execute(spec, checkpoint_sha256=SHA, checkpoint=ckpt, preferred=pref,
                                                  evaluation_summary=ev)
    assert not report.is_compatible
    assert any(fragment in v for v in report.violations), report.violations


def test_verification_refuses_wrong_file_hash_and_malformed_config():
    spec, ckpt, pref, _ = _artifact()
    report = VerifyModelArtifactUseCase().execute(spec, checkpoint_sha256="c" * 64, checkpoint=ckpt, preferred=pref)
    assert any("best.pt sha256" in v for v in report.violations)
    bad = copy.deepcopy(ckpt)
    bad["config"]["unknown_field"] = 1
    report = VerifyModelArtifactUseCase().execute(spec, checkpoint_sha256=SHA, checkpoint=bad, preferred=pref)
    assert any("fingerprint" in v for v in report.violations)


# ---------------- provider use case with fakes ----------------

LABEL = [[0, 1, 1, 2], [0, 0, 2, 2]]


class FakeSegmenter(IBodyYolkSegmenter):
    def __init__(self):
        self.calls = []

    def segment(self, image, return_probabilities=False):
        self.calls.append(return_probabilities)
        label = Grid(LABEL)
        return SegmentationResult(label_map=label, whole_body_mask=label > 0, yolk_mask=label == 2,
                                  height=2, width=4, probabilities="probs" if return_probabilities else None)


class FakeLoader(IBrightfieldImageLoader):
    def __init__(self, image):
        self.image, self.paths = image, []

    def load(self, path):
        self.paths.append(path)
        return self.image


class FakeInspector(IMaskQualityInspector):
    needs_probabilities = True

    def __init__(self):
        self.seen = []

    def inspect(self, image, result):
        self.seen.append(result.probabilities)
        return [QualityWarning("SMALL_FRAGMENTS", "info", "m", 1.0)]


def _provider(image):
    seg, loader, insp = FakeSegmenter(), FakeLoader(image), FakeInspector()
    prov = ModelProvenance("body_yolk_segmentation", "v2", SHA, "run", "cpu")
    use_case = ProduceAnatomicalSegmentationUseCase(seg, loader, insp, ImageInputPolicy(height=2, width=4), prov)
    return use_case, seg, loader, insp


def test_provider_implements_the_shared_port_and_derives_three_masks():
    use_case, seg, loader, insp = _provider(Shaped((2, 4)))
    assert isinstance(use_case, IAnatomicalSegmentationProvider)
    out = use_case.segment_file("larva.bmp")
    assert loader.paths == ["larva.bmp"] and out.source == "larva.bmp"
    assert seg.calls == [True] and insp.seen == ["probs"]
    assert out.whole_body_mask.rows == [[False, True, True, True], [False, False, True, True]]
    assert out.yolk_mask.rows == [[False, False, False, True], [False, False, True, True]]
    assert out.body_excluding_yolk_mask.rows == [[False, True, True, False], [False, False, False, False]]
    assert out.label_map.rows == LABEL
    assert out.warning_codes() == ("SMALL_FRAGMENTS",) and out.provenance.checkpoint_sha256 == SHA


def test_provider_rejects_unsupported_input_before_inference():
    use_case, seg, _, _ = _provider(Shaped((4, 2)))
    with pytest.raises(InvalidImageError, match="rotated"):
        use_case.segment_file("rotated.bmp")
    with pytest.raises(InvalidImageError, match="8-bit"):
        use_case.segment_array(Shaped((2, 4), "uint16"))
    assert seg.calls == []
