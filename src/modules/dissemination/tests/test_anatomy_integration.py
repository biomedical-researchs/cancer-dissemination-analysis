"""Dissemination receives Model 1 masks only through the shared port (standard library only; runs in CI)."""

import pytest

from src.modules.dissemination.application.use_cases.acquire_larva_anatomy import AcquireLarvaAnatomyUseCase
from src.modules.dissemination.domain.entities.dissemination_error import DisseminationError
from src.shared.contracts.anatomical_segmentation import AnatomicalSegmentation
from src.shared.contracts.anatomical_segmentation_provider import IAnatomicalSegmentationProvider
from src.shared.contracts.model_provenance import ModelProvenance
from src.shared.contracts.quality_warning import QualityWarning
from src.shared.exceptions import AppBaseError, InvalidImageError
from tests.fakes import Grid

SHA = "a" * 64
LABEL = [[0, 1, 1, 2], [0, 1, 2, 2]]


class FakeProvider(IAnatomicalSegmentationProvider):
    def __init__(self, seg=None, error=None):
        self.seg, self.error, self.calls = seg, error, []

    @property
    def provenance(self):
        return self.seg.provenance

    def segment_file(self, path):
        self.calls.append(path)
        if self.error:
            raise self.error
        return self.seg

    def segment_array(self, image, source="<array>"):
        raise NotImplementedError


def make_seg(model_name="body_yolk_segmentation", warnings=(), **override):
    label = Grid(LABEL)
    args = dict(source="larva.bmp", label_map=label, whole_body_mask=label > 0, yolk_mask=label == 2,
                body_excluding_yolk_mask=label == 1, height=2, width=4, warnings=warnings,
                provenance=ModelProvenance(model_name, "v2", SHA, "run", "cpu"))
    args.update(override)
    return AnatomicalSegmentation(**args)


def test_consistent_anatomy_is_passed_through():
    provider = FakeProvider(make_seg(warnings=(QualityWarning("SMALL_FRAGMENTS", "info", "m"),)))
    seg = AcquireLarvaAnatomyUseCase(provider).execute("larva.bmp")
    assert provider.calls == ["larva.bmp"]
    assert seg.body_excluding_yolk_mask.rows == [[False, True, True, False], [False, True, False, False]]
    assert seg.warning_codes() == ("SMALL_FRAGMENTS",)


@pytest.mark.parametrize("field", ["whole_body_mask", "yolk_mask", "body_excluding_yolk_mask"])
def test_masks_inconsistent_with_label_map_are_refused(field):
    wrong = Grid([[True] * 4, [True] * 4], "bool")
    with pytest.raises(DisseminationError, match=field):
        AcquireLarvaAnatomyUseCase(FakeProvider(make_seg(**{field: wrong}))).execute("larva.bmp")


def test_unexpected_producer_is_refused():
    with pytest.raises(DisseminationError, match="expected 'body_yolk_segmentation'"):
        AcquireLarvaAnatomyUseCase(FakeProvider(make_seg(model_name="other"))).execute("larva.bmp")


def test_critical_quality_warning_is_refused_unless_disabled():
    seg = make_seg(warnings=(QualityWarning("WHOLE_BODY_EMPTY", "critical", "no larva"),))
    with pytest.raises(DisseminationError, match="WHOLE_BODY_EMPTY"):
        AcquireLarvaAnatomyUseCase(FakeProvider(seg)).execute("larva.bmp")
    assert AcquireLarvaAnatomyUseCase(FakeProvider(seg), refuse_critical=False).execute("larva.bmp") is seg


def test_invalid_image_errors_propagate_unchanged():
    provider = FakeProvider(error=InvalidImageError("size 512x512 outside validated domain"))
    with pytest.raises(InvalidImageError):
        AcquireLarvaAnatomyUseCase(provider).execute("big.tif")
    assert issubclass(DisseminationError, AppBaseError)
