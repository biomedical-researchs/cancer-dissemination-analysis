"""Use case: Model 1 as the provider of anatomical masks for other modules."""

from __future__ import annotations

from typing import Any

from src.modules.body_yolk_segmentation.application.interfaces.body_yolk_segmenter import IBodyYolkSegmenter
from src.modules.body_yolk_segmentation.application.interfaces.brightfield_image_loader import IBrightfieldImageLoader
from src.modules.body_yolk_segmentation.application.interfaces.mask_quality_inspector import IMaskQualityInspector
from src.modules.body_yolk_segmentation.application.use_cases.segment_body_yolk import SegmentBodyYolkUseCase
from src.modules.body_yolk_segmentation.application.use_cases.validate_brightfield_input import (
    ValidateBrightfieldInputUseCase,
)
from src.modules.body_yolk_segmentation.domain.entities.image_input_policy import ImageInputPolicy
from src.modules.body_yolk_segmentation.domain.entities.segmentation_class import SegmentationClass
from src.shared.contracts.anatomical_segmentation import AnatomicalSegmentation
from src.shared.contracts.anatomical_segmentation_provider import IAnatomicalSegmentationProvider
from src.shared.contracts.model_provenance import ModelProvenance


class ProduceAnatomicalSegmentationUseCase(IAnatomicalSegmentationProvider):
    """Validate input -> segment (unchanged validated inference) -> QC flags -> shared contract.

    The masks are the arg-max of the network: no post-processing. The body
    excluding the yolk sac is the label-1 region of the same map, so
    whole body = body excluding yolk + yolk exactly.
    """

    def __init__(self, segmenter: IBodyYolkSegmenter, loader: IBrightfieldImageLoader,
                 inspector: IMaskQualityInspector, policy: ImageInputPolicy, provenance: ModelProvenance) -> None:
        self._segment = SegmentBodyYolkUseCase(segmenter)
        self._validate = ValidateBrightfieldInputUseCase(policy)
        self._loader = loader
        self._inspector = inspector
        self._provenance = provenance

    @property
    def provenance(self) -> ModelProvenance:
        return self._provenance

    def segment_file(self, path: str) -> AnatomicalSegmentation:
        return self.segment_array(self._loader.load(path), source=str(path))

    def segment_array(self, image: Any, source: str = "<array>") -> AnatomicalSegmentation:
        self._validate.execute(image, source)
        result = self._segment.execute(image, return_probabilities=self._inspector.needs_probabilities)
        warnings = tuple(self._inspector.inspect(image, result))
        return AnatomicalSegmentation(
            source=source,
            label_map=result.label_map,
            whole_body_mask=result.whole_body_mask,
            yolk_mask=result.yolk_mask,
            body_excluding_yolk_mask=result.label_map == int(SegmentationClass.BODY),
            height=result.height,
            width=result.width,
            provenance=self._provenance,
            warnings=warnings,
        )
