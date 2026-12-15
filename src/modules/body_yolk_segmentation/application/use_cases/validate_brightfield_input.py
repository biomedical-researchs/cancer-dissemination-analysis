"""Use case: refuse any input image outside Model 1's validated domain."""

from __future__ import annotations

from typing import Any

from src.modules.body_yolk_segmentation.domain.entities.image_input_policy import ImageInputPolicy
from src.shared.exceptions import InvalidImageError


class ValidateBrightfieldInputUseCase:
    """Checks pixel type, layout and size against the policy and raises with every violation."""

    def __init__(self, policy: ImageInputPolicy) -> None:
        self._policy = policy

    def execute(self, image: Any, source: str = "<array>") -> None:
        shape = getattr(image, "shape", None)
        dtype = getattr(image, "dtype", None)
        if shape is None or dtype is None:
            raise InvalidImageError(f"{source}: expected a NumPy image array, got {type(image).__name__}")
        problems = self._policy.violations(str(dtype), tuple(int(s) for s in shape))
        if problems:
            raise InvalidImageError(f"{source}: unsupported input image:\n  - " + "\n  - ".join(problems))
