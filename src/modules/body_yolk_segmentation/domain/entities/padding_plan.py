"""Symmetric padding to a size divisible by the network's down-sampling factor."""

from __future__ import annotations

from dataclasses import dataclass

from src.modules.body_yolk_segmentation.domain.entities.body_yolk_segmentation_error import (
    BodyYolkSegmentationError,
)


@dataclass(frozen=True)
class PaddingPlan:
    """How an image of ``height`` x ``width`` is padded and cropped back.

    The split matches MONAI ``DivisiblePad(method="symmetric")``: the smaller half
    goes before (top / left), the larger half after (bottom / right). For the
    S-BIAD954 lateral images (190 x 1024, divisor 16) this is 1 row top, 1 row
    bottom, no column padding: 190 -> 192. No resizing is ever applied, so the
    aspect ratio is preserved.
    """

    height: int
    width: int
    top: int
    bottom: int
    left: int
    right: int

    @classmethod
    def for_shape(cls, height: int, width: int, divisor: int) -> "PaddingPlan":
        if height <= 0 or width <= 0:
            raise BodyYolkSegmentationError(f"invalid image shape {height}x{width}")
        if divisor <= 0:
            raise BodyYolkSegmentationError(f"invalid divisor {divisor}")
        pad_h = (-height) % divisor
        pad_w = (-width) % divisor
        return cls(height, width, pad_h // 2, pad_h - pad_h // 2, pad_w // 2, pad_w - pad_w // 2)

    @property
    def padded_height(self) -> int:
        return self.height + self.top + self.bottom

    @property
    def padded_width(self) -> int:
        return self.width + self.left + self.right

    def crop_slices(self) -> tuple[slice, slice]:
        """Row / column slices that recover the original image from the padded one."""
        return slice(self.top, self.top + self.height), slice(self.left, self.left + self.width)
