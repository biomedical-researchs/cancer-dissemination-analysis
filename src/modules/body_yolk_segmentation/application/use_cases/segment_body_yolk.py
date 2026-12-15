"""Use case: segment one larva image and check the output contract."""

from __future__ import annotations

from typing import Any

from src.modules.body_yolk_segmentation.application.dtos.segmentation_result import SegmentationResult
from src.modules.body_yolk_segmentation.application.interfaces.body_yolk_segmenter import IBodyYolkSegmenter
from src.modules.body_yolk_segmentation.domain.entities.body_yolk_segmentation_error import (
    BodyYolkSegmentationError,
)


class SegmentBodyYolkUseCase:
    """Runs the segmenter and enforces that every output keeps the input resolution."""

    def __init__(self, segmenter: IBodyYolkSegmenter) -> None:
        self._segmenter = segmenter

    def execute(self, image: Any, return_probabilities: bool = False) -> SegmentationResult:
        shape = getattr(image, "shape", None)
        if shape is None or len(shape) not in (2, 3):
            raise BodyYolkSegmentationError("image must be a 2-D grayscale or (H, W, 3) RGB array")
        height, width = int(shape[0]), int(shape[1])
        result = self._segmenter.segment(image, return_probabilities=return_probabilities)
        for name in ("label_map", "whole_body_mask", "yolk_mask"):
            got = tuple(getattr(result, name).shape)
            if got != (height, width):
                raise BodyYolkSegmentationError(f"{name} has shape {got}, expected {(height, width)}")
        if (result.height, result.width) != (height, width):
            raise BodyYolkSegmentationError("result size does not match the input image")
        return result
