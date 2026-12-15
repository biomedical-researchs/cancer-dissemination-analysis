"""Dissemination use case wiring and alignment rule (standard library only; runs in CI)."""

import pytest

from src.modules.dissemination.application.interfaces.dissemination_quantifier import IDisseminationQuantifier
from src.modules.dissemination.application.interfaces.fluorescence_detector import IFluorescenceDetector
from src.modules.dissemination.application.interfaces.fluorescence_image_loader import IFluorescenceImageLoader
from src.modules.dissemination.application.use_cases.acquire_larva_anatomy import AcquireLarvaAnatomyUseCase
from src.modules.dissemination.application.use_cases.analyze_dissemination import AnalyzeDisseminationUseCase
from src.modules.dissemination.domain.entities.fluorescence_detection_settings import FluorescenceDetectionSettings
from src.modules.dissemination.tests.test_anatomy_integration import FakeProvider, make_seg
from src.shared.exceptions import InvalidImageError
from tests.fakes import Shaped


class Loader(IFluorescenceImageLoader):
    def __init__(self, shape):
        self.shape, self.calls = shape, []

    def load(self, path, channel):
        self.calls.append((path, channel))
        return Shaped(self.shape, "uint16")


class Detector(IFluorescenceDetector):
    def __init__(self):
        self.calls = 0

    def detect(self, fluorescence, whole_body_mask, settings):
        self.calls += 1
        return "detection"


class Quantifier(IDisseminationQuantifier):
    def quantify(self, fluorescence, detection, anatomy, settings, brightfield_path="", fluorescence_path=""):
        return (detection, anatomy.source, brightfield_path, fluorescence_path)


def build(shape):
    loader, detector = Loader(shape), Detector()
    uc = AnalyzeDisseminationUseCase(AcquireLarvaAnatomyUseCase(FakeProvider(make_seg())), loader, detector,
                                     Quantifier(), FluorescenceDetectionSettings(channel="green"))
    return uc, loader, detector


def test_aligned_pair_flows_through_all_steps():
    uc, loader, detector = build((2, 4))
    assert uc.execute("bf.png", "red.png") == ("detection", "larva.bmp", "bf.png", "red.png")
    assert loader.calls == [("red.png", "green")] and detector.calls == 1


@pytest.mark.parametrize("shape", [(2, 5), (4, 2), (2,)])
def test_size_mismatch_is_refused_without_resizing(shape):
    uc, _, detector = build(shape)
    with pytest.raises(InvalidImageError, match="aligned pixel for pixel"):
        uc.execute("bf.png", "red.png")
    assert detector.calls == 0
