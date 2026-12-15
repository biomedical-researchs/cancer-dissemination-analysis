"""Builds the complete, verified Model 1 anatomy provider (used by the composition roots)."""

from __future__ import annotations

from typing import Optional

from src.modules.body_yolk_segmentation.application.dtos.model_artifact_spec import ModelArtifactSpec
from src.modules.body_yolk_segmentation.application.use_cases.produce_anatomical_segmentation import (
    ProduceAnatomicalSegmentationUseCase,
)
from src.modules.body_yolk_segmentation.domain.entities.image_input_policy import ImageInputPolicy
from src.modules.body_yolk_segmentation.domain.entities.mask_quality_thresholds import MaskQualityThresholds
from src.modules.body_yolk_segmentation.infrastructure.numpy_mask_quality_inspector import NumpyMaskQualityInspector
from src.modules.body_yolk_segmentation.infrastructure.pillow_brightfield_image_loader import (
    PillowBrightfieldImageLoader,
)
from src.modules.body_yolk_segmentation.infrastructure.verified_checkpoint_loader import VerifiedCheckpointLoader


class AnatomyProviderFactory:
    """model directory + pinned spec -> ``IAnatomicalSegmentationProvider`` (CPU by default)."""

    @staticmethod
    def create(model_dir: str, spec: ModelArtifactSpec, device: str = "cpu",
               policy: Optional[ImageInputPolicy] = None,
               thresholds: Optional[MaskQualityThresholds] = None) -> ProduceAnatomicalSegmentationUseCase:
        segmenter, provenance, _ = VerifiedCheckpointLoader(spec).load(model_dir, device)
        return ProduceAnatomicalSegmentationUseCase(
            segmenter=segmenter,
            loader=PillowBrightfieldImageLoader(),
            inspector=NumpyMaskQualityInspector(thresholds or MaskQualityThresholds()),
            policy=policy or ImageInputPolicy(),
            provenance=provenance,
        )
