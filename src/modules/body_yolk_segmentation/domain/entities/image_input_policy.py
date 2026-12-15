"""Which input images Model 1 accepts: exactly the domain it was validated on."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple


@dataclass(frozen=True)
class ImageInputPolicy:
    """Strict input domain of the deployed Model 1.

    Model 1 was trained, selected and tested only on 8-bit lateral brightfield
    images of 190 x 1024 pixels (H x W). Other sizes are refused, not resized:
    resizing or cropping would be new, unvalidated preprocessing. This is a
    documented deployment limitation, not a property of the network (which is
    fully convolutional).
    """

    height: int = 190
    width: int = 1024
    dtype: str = "uint8"

    def violations(self, dtype: str, shape: Tuple[int, ...]) -> List[str]:
        """Every reason the image is unsupported; an empty list means it is accepted."""
        problems: List[str] = []
        if dtype != self.dtype:
            problems.append(f"pixel type {dtype} is not supported: Model 1 was validated on 8-bit ({self.dtype}) "
                            "images only; convert to 8-bit with a documented, validated procedure first")
        if len(shape) == 2:
            h, w = shape
        elif len(shape) == 3 and shape[2] == 3:
            h, w = shape[0], shape[1]
        elif len(shape) == 3:
            problems.append(f"{shape[2]} channels are not supported: expected grayscale (H, W) or RGB (H, W, 3)")
            return problems
        else:
            problems.append(f"array with shape {tuple(shape)} is not an image: expected (H, W) or (H, W, 3)")
            return problems
        if (h, w) != (self.height, self.width):
            hint = (" (the image looks rotated by 90 degrees; Model 1 expects the lateral orientation)"
                    if (h, w) == (self.width, self.height) else "")
            problems.append(f"image size {h}x{w} (HxW) is outside the validated domain {self.height}x{self.width}{hint}; "
                            "images are not resized or cropped automatically (current deployment limitation)")
        return problems
