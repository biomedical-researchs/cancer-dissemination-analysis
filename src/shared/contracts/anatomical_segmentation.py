"""Anatomical masks of one lateral brightfield larva image, at the image's original resolution."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Tuple

from src.shared.contracts.model_provenance import ModelProvenance
from src.shared.contracts.quality_warning import QualityWarning
from src.shared.exceptions import ContractViolationError


@dataclass(frozen=True)
class AnatomicalSegmentation:
    """Everything a consumer module receives about the larva's anatomy.

    All arrays are ``height`` x ``width``, the size of the input image, pixel for
    pixel (no resizing, cropping or padding is left in the output):

    label_map:                 uint8, values of ``AnatomicalLabel`` (0 / 1 / 2)
    whole_body_mask:           bool, larva including the yolk sac
    yolk_mask:                 bool, yolk sac
    body_excluding_yolk_mask:  bool, larva without the yolk sac

    ``warnings`` are quality-control flags; the masks are the raw model output
    (arg-max of the network), without post-processing.
    """

    source: str
    label_map: Any
    whole_body_mask: Any
    yolk_mask: Any
    body_excluding_yolk_mask: Any
    height: int
    width: int
    provenance: ModelProvenance
    warnings: Tuple[QualityWarning, ...] = ()

    def __post_init__(self) -> None:
        if self.height < 1 or self.width < 1:
            raise ContractViolationError(f"invalid size {self.height}x{self.width}")
        for name in ("label_map", "whole_body_mask", "yolk_mask", "body_excluding_yolk_mask"):
            shape = getattr(getattr(self, name), "shape", None)
            if shape is None or tuple(shape) != (self.height, self.width):
                raise ContractViolationError(f"{name} has shape {shape}, expected {(self.height, self.width)}")
        if not all(isinstance(w, QualityWarning) for w in self.warnings):
            raise ContractViolationError("warnings must be QualityWarning instances")

    @property
    def has_critical_warning(self) -> bool:
        return any(w.severity == "critical" for w in self.warnings)

    def warning_codes(self) -> Tuple[str, ...]:
        return tuple(w.code for w in self.warnings)
