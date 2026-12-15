"""Application layer: config, split integrity, cross-split pair resolution, inference contract."""

import dataclasses

import pytest

from src.modules.body_yolk_segmentation.application.dtos.near_duplicate_pair import NearDuplicatePair
from src.modules.body_yolk_segmentation.application.dtos.segmentation_result import SegmentationResult
from src.modules.body_yolk_segmentation.application.dtos.split_sample import SplitSample
from src.modules.body_yolk_segmentation.application.dtos.training_config import TrainingConfig
from src.modules.body_yolk_segmentation.application.interfaces.body_yolk_segmenter import IBodyYolkSegmenter
from src.modules.body_yolk_segmentation.application.use_cases.resolve_cross_split_pairs import (
    ResolveCrossSplitPairsUseCase,
)
from src.modules.body_yolk_segmentation.application.use_cases.segment_body_yolk import SegmentBodyYolkUseCase
from src.modules.body_yolk_segmentation.application.use_cases.verify_split_integrity import (
    VerifySplitIntegrityUseCase,
)
from src.modules.body_yolk_segmentation.domain.entities.body_yolk_segmentation_error import (
    BodyYolkSegmentationError,
)


def _config(**kw) -> TrainingConfig:
    base = dict(dataset_version="v", split_version="s", norm_mean=193.6598, norm_std=53.7949)
    base.update(kw)
    return TrainingConfig(**base)


def test_training_config_defaults_match_specification() -> None:
    c = _config()
    assert (c.seed, c.max_epochs, c.batch_size, c.learning_rate) == (20261214, 50, 4, 1e-4)
    assert (c.early_stopping_patience, c.use_amp, c.in_channels, c.out_channels) == (10, True, 1, 3)
    assert c.pad_divisor == 16


def test_training_config_roundtrip_and_fingerprint() -> None:
    c = _config()
    again = TrainingConfig.from_dict(c.to_dict())
    assert again == c and again.fingerprint() == c.fingerprint()
    assert dataclasses.replace(c, learning_rate=2e-4).fingerprint() != c.fingerprint()
    with pytest.raises(BodyYolkSegmentationError):
        TrainingConfig.from_dict({**c.to_dict(), "unexpected": 1})


@pytest.mark.parametrize("bad", [dict(norm_std=0.0), dict(out_channels=2), dict(pad_divisor=8),
                                 dict(unet_channels=(8, 16)), dict(selection_metric="val_loss")])
def test_training_config_rejects_invalid_values(bad: dict) -> None:
    with pytest.raises(BodyYolkSegmentationError):
        _config(**bad)


def _s(stem, split, **kw) -> SplitSample:
    base = dict(group_id=f"G_{stem}", fish_key=f"F_{stem}", experiment=f"E_{stem}", date_iso="",
                source_image_sha256=f"src_{stem}", image_sha256=f"img_{stem}", mask_sha256=f"msk_{stem}")
    base.update(kw)
    return SplitSample(stem=stem, split=split, **base)


def test_split_integrity_clean() -> None:
    report = VerifySplitIntegrityUseCase().execute([_s("a", "train"), _s("b", "val"), _s("c", "test")])
    assert report.is_clean
    assert report.samples_per_split == {"train": 1, "val": 1, "test": 1}


@pytest.mark.parametrize("samples,expected", [
    ([_s("a", "train", fish_key="F1"), _s("b", "val", fish_key="F1")], "fish_key"),
    ([_s("a", "train", experiment="E1"), _s("b", "test", experiment="E1")], "experiment"),
    ([_s("a", "train", group_id="G1"), _s("b", "val", group_id="G1")], "group_id"),
    ([_s("a", "train", date_iso="2020-12-14"), _s("b", "val", date_iso="2020-12-14")], "date_iso"),
    ([_s("a", "train", source_image_sha256="x"), _s("b", "test", source_image_sha256="x")], "exact duplicate"),
    ([_s("a", "train", image_sha256="y"), _s("b", "val", image_sha256="y")], "image_sha256"),
    ([_s("a", "train"), _s("a", "val")], "more than once"),
    ([_s("a", "holdout")], "invalid split"),
])
def test_split_integrity_detects_leakage(samples, expected) -> None:
    report = VerifySplitIntegrityUseCase().execute(samples)
    assert not report.is_clean
    assert any(expected in v for v in report.violations), report.violations


def test_split_integrity_ignores_unknown_values_and_checks_confirmed_pairs() -> None:
    samples = [_s("a", "train", date_iso=""), _s("b", "val", date_iso="")]
    assert VerifySplitIntegrityUseCase().execute(samples).is_clean
    report = VerifySplitIntegrityUseCase().execute(samples, confirmed_duplicate_pairs=[("a", "b")])
    assert any("confirmed duplicate" in v for v in report.violations)


def test_resolve_cross_split_pairs_is_conservative() -> None:
    split_of = {"tr1": "train", "tr2": "train", "va1": "val", "te1": "test", "va2": "val"}
    pairs = [
        NearDuplicatePair("tr1", "va1", "uncertain", True),                 # -> exclude va1
        NearDuplicatePair("te1", "tr2", "uncertain", True),                 # -> exclude te1
        NearDuplicatePair("va2", "te1", "uncertain", True),                 # -> exclude te1 (again)
        NearDuplicatePair("tr1", "tr2", "uncertain", True),                 # same split
        NearDuplicatePair("tr2", "va2", "uncertain", True, decision="not_duplicate"),
        NearDuplicatePair("tr1", "gone", "uncertain", True),                # not in dataset
        NearDuplicatePair("tr1", "va2", "not_duplicate", False),            # automatic negative
    ]
    res = ResolveCrossSplitPairsUseCase().execute(split_of, pairs)
    actions = [(r.a, r.b, r.action, r.excluded_stem) for r in res]
    assert len(res) == 6  # the automatic not_duplicate pair is not reported
    assert actions == [
        ("tr1", "va1", "exclude", "va1"),
        ("te1", "tr2", "exclude", "te1"),
        ("va2", "te1", "exclude", "te1"),
        ("tr1", "tr2", "same_split", ""),
        ("tr2", "va2", "not_duplicate", ""),
        ("tr1", "gone", "not_in_dataset", ""),
    ]
    assert ResolveCrossSplitPairsUseCase.excluded_stems(res) == {"va1", "te1"}
    assert all(r.excluded_from_split != "train" for r in res)


class _Arr:
    def __init__(self, *shape):
        self.shape = shape


class _FakeSegmenter(IBodyYolkSegmenter):
    def __init__(self, out_shape):
        self.out_shape = out_shape

    def segment(self, image, return_probabilities=False):
        h, w = self.out_shape
        return SegmentationResult(_Arr(h, w), _Arr(h, w), _Arr(h, w), h, w)


def test_segment_use_case_enforces_original_resolution() -> None:
    ok = SegmentBodyYolkUseCase(_FakeSegmenter((190, 1024))).execute(_Arr(190, 1024))
    assert (ok.height, ok.width) == (190, 1024)
    with pytest.raises(BodyYolkSegmentationError):
        SegmentBodyYolkUseCase(_FakeSegmenter((192, 1024))).execute(_Arr(190, 1024))
    with pytest.raises(BodyYolkSegmentationError):
        SegmentBodyYolkUseCase(_FakeSegmenter((190, 1024))).execute(object())
