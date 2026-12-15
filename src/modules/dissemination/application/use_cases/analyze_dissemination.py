"""Use case: brightfield + aligned red fluorescence -> dissemination measurements."""

from __future__ import annotations

from src.modules.dissemination.application.dtos.dissemination_analysis import DisseminationAnalysis
from src.modules.dissemination.application.interfaces.dissemination_quantifier import IDisseminationQuantifier
from src.modules.dissemination.application.interfaces.fluorescence_detector import IFluorescenceDetector
from src.modules.dissemination.application.interfaces.fluorescence_image_loader import IFluorescenceImageLoader
from src.modules.dissemination.application.use_cases.acquire_larva_anatomy import AcquireLarvaAnatomyUseCase
from src.modules.dissemination.domain.entities.fluorescence_detection_settings import FluorescenceDetectionSettings
from src.shared.exceptions import InvalidImageError


class AnalyzeDisseminationUseCase:
    """1. anatomy from Model 1 (shared port), 2. fluorescence image of exactly the same size,
    3. detection, 4. measurements inside the larva.

    The two images must already be registered (same field of view, pixel for pixel). Only
    equal size is checked; nothing is resized, shifted or cropped.
    """

    def __init__(self, anatomy: AcquireLarvaAnatomyUseCase, loader: IFluorescenceImageLoader,
                 detector: IFluorescenceDetector, quantifier: IDisseminationQuantifier,
                 settings: FluorescenceDetectionSettings) -> None:
        self._anatomy = anatomy
        self._loader = loader
        self._detector = detector
        self._quantifier = quantifier
        self.settings = settings

    def execute(self, brightfield_path: str, fluorescence_path: str) -> DisseminationAnalysis:
        fluorescence = self._loader.load(fluorescence_path, self.settings.channel)
        anatomy = self._anatomy.execute(brightfield_path)
        shape = tuple(getattr(fluorescence, "shape", ()))
        if shape != (anatomy.height, anatomy.width):
            raise InvalidImageError(
                f"{fluorescence_path}: fluorescence image is {shape[0] if shape else '?'}x"
                f"{shape[1] if len(shape) > 1 else '?'} but the brightfield image is {anatomy.height}x{anatomy.width}; "
                "the images must be aligned pixel for pixel (nothing is resized or shifted)")
        detection = self._detector.detect(fluorescence, anatomy.whole_body_mask, self.settings)
        return self._quantifier.quantify(fluorescence, detection, anatomy, self.settings,
                                         brightfield_path=brightfield_path, fluorescence_path=fluorescence_path)
